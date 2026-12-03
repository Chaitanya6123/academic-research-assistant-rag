"""
Streamlit interface for the academic research assistant.

Run from the repository root:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import streamlit as st

# Streamlit adds app/ to the import path, so add the repository root too.
ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ui_helpers import (  # noqa: E402
    CITATION_STATUS_LABELS,
    build_report,
    cited_chunk_numbers,
    directory_signature,
    escape_markdown,
    passage_score,
    save_uploads,
)
from src.config import load_settings  # noqa: E402
from src.evaluation.evidence_checker import EvidenceChecker  # noqa: E402
from src.generation.answer_generator import (  # noqa: E402
    AnswerGenerationError,
    AnswerGenerator,
)
from src.generation.offline_generator import (  # noqa: E402
    OfflineExtractiveGenerator,
)
from src.generation.ollama_generator import OllamaGenerator  # noqa: E402
from src.generation.prompts import format_page_numbers  # noqa: E402
from src.pipeline import PipelineError, RAGPipeline  # noqa: E402

UPLOAD_ROOT = ROOT / "data" / "processed" / "uploads"
HISTORY_LIMIT = 10

CHUNKING_LABELS = {
    "Fixed-size": "fixed_size",
    "Section-based": "section_based",
}

st.set_page_config(
    page_title="Academic Research Assistant",
    page_icon="📚",
    layout="wide"
)


@st.cache_resource(show_spinner=False, max_entries=3)
def load_pipeline(directory, signature, strategy, embedding_model, semantic):
    """
    Build the pipeline once and reuse it between interactions.

    `signature` is unused inside the function; it invalidates the cache
    when the PDF files change.
    """

    return RAGPipeline.from_pdf_directory(
        directory,
        strategy=strategy,
        embedding_model=embedding_model,
        use_semantic=semantic,
    )


def render_sidebar(settings):
    """Collect paper, retrieval, and answer settings."""

    st.sidebar.header("1. Research Papers")

    origin = st.sidebar.radio(
        "Paper source", ["Project folder", "Upload PDFs"]
    )
    directory = None

    if origin == "Upload PDFs":
        uploads = st.sidebar.file_uploader(
            "Upload academic papers", type="pdf",
            accept_multiple_files=True
        )

        if uploads:
            directory = save_uploads(
                [(f.name, f.getvalue()) for f in uploads], UPLOAD_ROOT
            )
    else:
        directory = settings.papers_directory
        count = len(directory_signature(directory))
        st.sidebar.caption(f"{count} PDF(s) found in {directory.name}/")

    chunking = st.sidebar.selectbox("Chunking Strategy", list(CHUNKING_LABELS))

    st.sidebar.header("2. Retrieval Settings")

    method = st.sidebar.selectbox(
        "Retrieval Method",
        ["Hybrid", "Keyword", "Semantic"]
    )

    top_k = st.sidebar.slider(
        "Number of passages to retrieve",
        min_value=1,
        max_value=10,
        value=min(max(settings.top_k, 1), 10)
    )

    st.sidebar.header("3. Answer Settings")

    generator_choice = st.sidebar.radio(
        "Answer Generator",
        ["OpenAI", "Ollama (local)", "Offline preview"],
        help="Choose between the OpenAI API, a local Ollama model, "
             "or an extractive preview that does not use an LLM.",
    )

    threshold = st.sidebar.slider(
        "Evidence similarity threshold",
        min_value=0.05,
        max_value=0.80,
        value=min(max(settings.evidence_threshold, 0.05), 0.80),
        step=0.05,
        help="Higher values require closer wording before a sentence is "
             "marked as supported.",
    )

    return {
        "directory": directory,
        "chunking": CHUNKING_LABELS[chunking],
        "method": method.lower(),
        "top_k": top_k,
        "generator": generator_choice,
        "offline": generator_choice == "Offline preview",
        "threshold": threshold,
    }


def answer_question(question, options, settings):
    """Run the full pipeline and return the result, or show an error."""

    if options["directory"] is None:
        st.error("Upload at least one PDF before asking a question.")
        return None

    try:
        # Check the API key first so users are not left waiting on indexing.
        if options["generator"] == "Offline preview":
            generator = OfflineExtractiveGenerator()

        elif options["generator"] == "Ollama (local)":
            generator = OllamaGenerator()

        else:
            generator = AnswerGenerator(model=settings.llm_model)

    except ValueError:
        st.error(
            "OPENAI_API_KEY is not configured. Add it to your .env file, "
            "or select Ollama (local) or Offline preview."
        )
        return None

    try:
        arguments = (
            str(options["directory"]),
            directory_signature(options["directory"]),
            options["chunking"],
            settings.embedding_model,
            options["method"] != "keyword",
        )

        with st.spinner("Reading and indexing papers..."):
            pipeline = load_pipeline(*arguments)

        # Do not cache a failed model download; allow a later retry.
        if pipeline.semantic_error:
            load_pipeline.clear(*arguments)

        if pipeline.skipped_files:
            st.warning(
                "No text could be read from: "
                + escape_markdown(", ".join(pipeline.skipped_files))
            )

        method = options["method"]

        if method not in pipeline.available_methods:
            st.warning(
                f"{method.title()} retrieval is unavailable (the embedding "
                "model could not be loaded), so keyword retrieval was used."
            )

            if pipeline.semantic_error:
                st.caption(escape_markdown(pipeline.semantic_error[:300]))

            method = "keyword"

        # Apply the sidebar threshold to this request only.
        request_pipeline = pipeline.with_checker(
            EvidenceChecker(options["threshold"])
        )

        with st.spinner("Retrieving evidence and writing the answer..."):
            result = request_pipeline.ask(
                question, generator, method, options["top_k"]
            )

    except (PipelineError, AnswerGenerationError) as error:
        st.error(escape_markdown(str(error)))
        return None
    except Exception as error:  # show a message instead of a traceback
        st.error(f"Unexpected error: {type(error).__name__}")
        st.caption(escape_markdown(str(error)[:300]))
        return None

    result["papers"] = pipeline.sources
    result["offline"] = options["offline"]
    return result


def render_answer(result):
    """Show the answer followed by its numbered reference list."""

    if result["offline"]:
        st.warning(
            "Offline preview: these are quoted sentences, "
            "not a language-model answer."
        )

    if result["abstained"]:
        st.info(escape_markdown(result["answer"]))
        return

    with st.container(border=True):
        # Keep the [n] markers and paragraphs, but neutralize other Markdown.
        st.markdown(escape_markdown(result["formatted_answer"]))

    if result["invalid_count"]:
        st.error(
            f"{result['invalid_count']} citation(s) could not be verified. "
            "Check these claims against the original papers."
        )

        for citation in result["citations"]:
            if citation["status"] != "verified":
                st.markdown(
                    f"- {escape_markdown(citation['raw'])}: "
                    f"{CITATION_STATUS_LABELS[citation['status']]}"
                )
    elif not result["citations"]:
        st.warning("This answer contains no citations.")

    st.subheader("References")

    for reference in result["references"]:
        pages = format_page_numbers(reference["page_numbers"])
        st.markdown(
            f"**\\[{reference['number']}\\]** "
            f"{escape_markdown(reference['source'])}, page(s) {pages}"
        )

    if not result["references"]:
        st.write("No verified references.")


def render_passages(result):
    """List retrieved passages and mark the cited ones."""

    if not result["passages"]:
        st.write("No passages matched this question.")
        return

    cited = cited_chunk_numbers(result)

    for number, passage in enumerate(result["passages"], start=1):
        marker = "✅ Cited" if number in cited else "Retrieved"
        title = (
            f"{number}. {marker}: {escape_markdown(passage.get('source', ''))}"
            f", page(s) {format_page_numbers(passage.get('page_numbers'))}"
        )

        with st.expander(title, expanded=number in cited):
            details = [passage_score(passage, result["retrieval_method"])]

            if passage.get("section"):
                details.append(f"Section: {passage['section']}")

            st.caption(" | ".join(d for d in details if d))
            # Plain text display: PDF content is never rendered as markup.
            st.text(passage["text"])


def render_evidence(result):
    """Show sentence-by-sentence evidence support."""

    check = result["evidence_check"]

    if not check or not check["sentence_results"]:
        st.write("There are no factual sentences to check.")
        return

    first, second, third = st.columns(3)
    first.metric("Sentences", check["total_sentences"])
    second.metric("Supported", check["supported_count"])
    third.metric("Needs review", check["unsupported_count"])

    st.caption(
        "This check compares wording only. A supported label does not prove "
        "a claim is correct, and a faithful paraphrase may be flagged."
    )

    for item in check["sentence_results"]:
        supported = item["status"] == "supported"

        with st.container(border=True):
            label = "🟢 Supported" if supported else "🟠 Needs review"
            st.markdown(f"**{label}** ({item['similarity_score']:.2f})")
            st.markdown(escape_markdown(item["sentence"]))

            if item["unmatched_numbers"]:
                st.warning(
                    "Numbers not found in the closest passage: "
                    + ", ".join(item["unmatched_numbers"])
                )

            if supported:
                with st.expander(
                    f"Closest evidence (passage {item['evidence_index'] + 1})"
                ):
                    st.text(item["matched_text"])


def render_results(result):
    """Display one result across clearly labelled tabs."""

    st.markdown(f"**Question:** {escape_markdown(result['question'])}")
    st.caption(
        f"Method: {result['retrieval_method']} | "
        f"Passages: {len(result['passages'])} | "
        f"Papers searched: {len(result['papers'])} | "
        f"Model: {result['model']} | "
        f"Time: {result['elapsed_seconds']:.1f} s"
    )

    answer_tab, passage_tab, evidence_tab = st.tabs(
        ["Answer & Citations", "Retrieved Passages", "Evidence Check"]
    )

    with answer_tab:
        render_answer(result)

    with passage_tab:
        render_passages(result)

    with evidence_tab:
        render_evidence(result)

    st.download_button(
        "Download report (Markdown)",
        build_report(result),
        file_name="research_answer.md",
        mime="text/markdown",
        on_click="ignore",
    )


def render_evaluation_dashboard():
    """Display the project's retrieval and answer evaluation results."""

    with st.expander("Evaluation Dashboard", expanded=False):
        st.write(
            "Experimental results from evaluating retrieval methods, "
            "chunking strategies, and answer generation."
        )

        # Overall retrieval experiment metrics.
        col1, col2, col3 = st.columns(3)
        col1.metric("Evaluation Questions", "40")
        col2.metric("Research Papers", "10")
        col3.metric("Retrieval Configurations", "6")

        figures_dir = ROOT / "docs" / "results" / "figures"

        st.subheader("Retrieval Performance")

        chart_choice = st.radio(
            "Choose an evaluation graph",
            ["MRR Comparison", "Recall Comparison", "Chunking Comparison"],
            horizontal=True,
        )

        if chart_choice == "MRR Comparison":
            st.write(
                "Mean Reciprocal Rank measures how highly the first "
                "relevant result appears in the retrieved passages."
            )
            image_path = figures_dir / "mrr_comparison.png"

        elif chart_choice == "Recall Comparison":
            st.write(
                "Recall measures how many relevant pages are retrieved "
                "within the top results."
            )
            image_path = figures_dir / "recall_comparison.png"

        else:
            st.write(
                "This comparison shows the effect of fixed-size and "
                "section-based chunking on retrieval performance."
            )
            image_path = figures_dir / "chunking_comparison.png"

        if image_path.exists():
            st.image(str(image_path), width="stretch")
        else:
            st.warning("The selected evaluation graph was not found.")

        st.subheader("Best Retrieval Configuration")

        col1, col2 = st.columns(2)
        col1.metric("Highest MRR", "0.808")
        col2.metric("Highest Recall@5", "0.975")

        st.success(
            "Section-based keyword retrieval achieved the highest MRR "
            "of 0.808. Section-based keyword and hybrid retrieval tied "
            "for the highest Recall@5 of 0.975."
        )

        with st.expander("Answer Generation Pilot Results"):
            st.write(
                "A three-question pilot was conducted using Ollama "
                "with the qwen2.5:3b model."
            )

            col1, col2, col3 = st.columns(3)
            col1.metric("Questions Completed", "3")
            col2.metric("Answer F1", "0.132")
            col3.metric("Supported Sentence Rate", "100%")

            st.caption(
                "This was a small pilot, not a full comparison of "
                "OpenAI, Ollama, and Offline Preview."
            )


def main():
    """Render the research assistant interface."""

    st.title("Academic Research Assistant")
    st.write(
        "Ask questions about academic research papers and receive "
        "answers grounded in retrieved evidence."
    )

    try:
        settings = load_settings()
    except ValueError as error:
        st.error(escape_markdown(f"Configuration error: {error}"))
        return

    options = render_sidebar(settings)
    history = st.session_state.setdefault("history", [])

    st.subheader("Ask a Research Question")

    # A form submits the latest text with a single click.
    with st.form("question_form"):
        question = st.text_area(
            "Enter your question",
            placeholder=(
                "Example: How does retrieval-augmented generation work?"
            ),
            height=120,
            max_chars=2000,
        )
        submitted = st.form_submit_button("Submit Question", type="primary")

    if submitted:
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            result = answer_question(question.strip(), options, settings)

            # Keep results so they survive other widget interactions.
            st.session_state["current"] = result

            if result:
                history.insert(0, result)
                del history[HISTORY_LIMIT:]

    st.divider()
    st.subheader("Research Results")

    current = st.session_state.get("current")

    if current:
        render_results(current)
    else:
        st.write(
            "Your answers, source citations, retrieved passages, "
            "and evidence checks will appear here."
        )

    if len(history) > 1:
        with st.expander("Earlier questions this session"):
            for index, item in enumerate(history):
                if st.button(
                    escape_markdown(item["question"][:90]),
                    key=f"history_{index}",
                ):
                    st.session_state["current"] = item
                    st.rerun()
    render_evaluation_dashboard()


if __name__ == "__main__":
    main()
