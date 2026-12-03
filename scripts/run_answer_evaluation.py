"""
Compare answer quality and citation support across retrieval methods.

Examples (from the repository root):
    python -m scripts.run_answer_evaluation --limit 3
    python -m scripts.run_answer_evaluation
    python -m scripts.run_answer_evaluation --offline --methods keyword
    python -m scripts.run_answer_evaluation --score-manual PATH/results.csv

A full run sends (questions x methods) API requests: 40 x 3 = 120.
"""

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

from src.config import PROJECT_ROOT, load_settings
from src.evaluation.answer_evaluation import (
    evaluate_methods,
    load_questions,
    summarize,
    summarize_manual_scores,
    to_markdown_table,
)
from src.evaluation.evidence_checker import EvidenceChecker
from src.generation.answer_generator import AnswerGenerator
from src.generation.offline_generator import OfflineExtractiveGenerator
from src.generation.ollama_generator import OllamaGenerator
from src.pipeline import (
    CHUNKING_STRATEGIES,
    RETRIEVAL_METHODS,
    PipelineError,
    RAGPipeline,
)

OFFLINE_WARNING = (
    "OFFLINE PREVIEW RUN: no language model was used. These numbers only "
    "show that the code runs and must NOT be reported as results."
)


def parse_arguments(argv=None):
    """Read command-line options."""

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--questions", type=Path, default=(
        PROJECT_ROOT / "data/evaluation/evaluation_questions.json"))
    parser.add_argument("--papers", type=Path, help="Folder of PDF papers.")
    parser.add_argument("--methods", nargs="+", choices=RETRIEVAL_METHODS,
                        default=["keyword", "semantic", "hybrid"])
    parser.add_argument("--chunking", choices=list(CHUNKING_STRATEGIES),
                        default="fixed_size")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--limit", type=int, help="Only the first N questions.")
    parser.add_argument("--output", type=Path,
                        default=PROJECT_ROOT / "results/answer_evaluation")
    parser.add_argument("--offline", action="store_true",
                        help="Use the offline preview instead of the LLM.")
    parser.add_argument("--ollama", action="store_true",
                        help="Use a local Ollama model instead of OpenAI.")
    parser.add_argument("--allow-missing", action="store_true",
                        help="Run even if some referenced papers are absent.")
    parser.add_argument("--score-manual", type=Path,
                        help="Summarize human scores from a results CSV.")

    arguments = parser.parse_args(argv)

    if arguments.offline and arguments.ollama:
        parser.error("--offline and --ollama cannot be used together.")

    for name in ("top_k", "limit"):
        value = getattr(arguments, name)

        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive.")

    return arguments


def spreadsheet_safe(value):
    """Stop spreadsheet programs from running text cells as formulas."""

    if isinstance(value, str) and value.startswith(("=", "+", "-", "@")):
        return "'" + value

    return value


def save_results(rows, summary, metadata, output_root):
    """Write per-question CSV, JSON summary, and a Markdown report."""

    folder = output_root / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True, exist_ok=False)

    # Failed rows have fewer metrics, so collect every column name.
    columns = list(dict.fromkeys(key for row in rows for key in row))

    with (folder / "results.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(
            {k: spreadsheet_safe(v) for k, v in row.items()} for row in rows
        )

    (folder / "summary.json").write_text(
        json.dumps({"metadata": metadata, "summary": summary}, indent=4),
        encoding="utf-8",
    )

    report = ["# Answer Quality by Retrieval Method", ""]

    if metadata["offline"]:
        report += [f"**{OFFLINE_WARNING}**", ""]

    report += [f"- {key}: {value}" for key, value in metadata.items()]
    report += ["", to_markdown_table(summary), ""]
    (folder / "summary.md").write_text("\n".join(report), encoding="utf-8")

    return folder


def main(argv=None):
    """Run the evaluation, or summarize manual scores."""

    arguments = parse_arguments(argv)

    try:
        if arguments.score_manual:
            # utf-8-sig also reads CSV files re-saved by Excel.
            with arguments.score_manual.open(
                "r", encoding="utf-8-sig", newline=""
            ) as file:
                rows = list(csv.DictReader(file))

            print(to_markdown_table(summarize_manual_scores(rows)))
            return 0

        settings = load_settings()
        questions = load_questions(arguments.questions)[:arguments.limit]
        papers = arguments.papers or settings.papers_directory

        # Missing papers would make the scores meaningless.
        needed = {q["source"] for q in questions}
        missing = sorted(n for n in needed if not (papers / n).is_file())

        if missing and not arguments.allow_missing:
            print(f"Missing papers in {papers}:")
            print("\n".join(f"  - {name}" for name in missing))
            print("Add them, or pass --allow-missing for a partial run.")
            return 1

        pipeline = RAGPipeline.from_pdf_directory(
            papers,
            strategy=arguments.chunking,
            embedding_model=settings.embedding_model,
            use_semantic=set(arguments.methods) != {"keyword"},
            checker=EvidenceChecker(settings.evidence_threshold),
        )

        unavailable = [
            m for m in arguments.methods if m not in pipeline.available_methods
        ]

        if unavailable:
            print(f"Cannot run {unavailable}: {pipeline.semantic_error}")
            return 1

        if arguments.offline:
            generator = OfflineExtractiveGenerator()
        elif arguments.ollama:
            generator = OllamaGenerator()
        else:
            generator = AnswerGenerator(model=settings.llm_model)

    except (OSError, ValueError, PipelineError) as error:
        print(f"Error: {error}")
        return 1

    if arguments.offline:
        print(OFFLINE_WARNING)

    top_k = arguments.top_k or settings.top_k

    rows = evaluate_methods(
        pipeline, generator, questions, arguments.methods, top_k,
        progress=lambda r: print(
            f"[{r['method']}] {r['question_id']}: {r['error'] or 'done'}"
        ),
    )
    summary = summarize(rows)

    metadata = {
        "offline": arguments.offline,
        "generator": (
            "offline" if arguments.offline
            else "ollama" if arguments.ollama
            else "openai"
        ),
        "model": generator.model,
        "embedding_model": settings.embedding_model,
        "chunking": arguments.chunking,
        "top_k": top_k,
        "questions": len(questions),
        "evidence_threshold": settings.evidence_threshold,
        "missing_papers": missing,
        "questions_sha256": hashlib.sha256(
            arguments.questions.read_bytes()
        ).hexdigest()[:16],
    }
    folder = save_results(rows, summary, metadata, arguments.output)

    print("\n" + to_markdown_table(summary))
    print(f"\nSaved to: {folder}")

    # Non-zero exit tells the user that some questions failed.
    return 2 if any(row["error"] for row in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
