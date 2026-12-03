"""Compare retrieval methods and chunking strategies using page-level metrics."""

import csv
import json
from datetime import datetime
from pathlib import Path

from src.config import load_settings
from src.pipeline import RAGPipeline

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_FILE = ROOT / "data/evaluation/evaluation_questions.json"
OUTPUT_ROOT = ROOT / "results/retrieval_evaluation"

METHODS = ("keyword", "semantic", "hybrid")
STRATEGIES = ("fixed_size", "section_based")
TOP_K = 5
K_VALUES = (1, 3, 5)


def relevant_pages_found(passages, question, k):
    """Return unique relevant pages found in the top k retrieved chunks."""
    expected_source = question["source"]
    relevant_pages = set(question["relevant_pages"])
    found_pages = set()

    for passage in passages[:k]:
        if passage.get("source") == expected_source:
            found_pages.update(
                set(passage.get("page_numbers", [])) & relevant_pages
            )

    return found_pages


def evaluate_question(passages, question):
    """Calculate page-level Recall@K and chunk-rank reciprocal rank."""
    relevant_pages = set(question["relevant_pages"])
    total_relevant_pages = len(relevant_pages)

    recalls = {}
    for k in K_VALUES:
        found = relevant_pages_found(passages, question, k)
        recalls[f"recall@{k}"] = (
            len(found) / total_relevant_pages
            if total_relevant_pages else 0.0
        )

    first_relevant_rank = None

    for rank, passage in enumerate(passages, start=1):
        if (
            passage.get("source") == question["source"]
            and set(passage.get("page_numbers", [])) & relevant_pages
        ):
            first_relevant_rank = rank
            break

    reciprocal_rank = (
        1 / first_relevant_rank
        if first_relevant_rank is not None else 0.0
    )

    return {
        **recalls,
        "reciprocal_rank": reciprocal_rank,
        "first_relevant_rank": first_relevant_rank,
    }


def evaluate_configuration(pipeline, questions, strategy, method):
    """Evaluate one retrieval method for one chunking strategy."""
    if method not in pipeline.available_methods:
        raise RuntimeError(
            f"{method} retrieval unavailable: {pipeline.semantic_error}"
        )

    rows = []
    metric_totals = {
        f"recall@{k}": 0.0 for k in K_VALUES
    }
    metric_totals["mrr"] = 0.0

    for number, question in enumerate(questions, start=1):
        passages = pipeline.retrieve(
            question["question"],
            method=method,
            top_k=TOP_K,
        )

        scores = evaluate_question(passages, question)
        relevant_pages = set(question["relevant_pages"])

        found_at_5 = relevant_pages_found(passages, question, TOP_K)

        for metric in metric_totals:
            score_name = "reciprocal_rank" if metric == "mrr" else metric
            metric_totals[metric] += scores[score_name]

        retrieved_pages = [
            f'{passage["source"]}:'
            f'{",".join(map(str, passage.get("page_numbers", [])))}'
            for passage in passages
        ]

        rows.append({
            "strategy": strategy,
            "method": method,
            "question_id": question["question_id"],
            "question": question["question"],
            "source": question["source"],
            "relevant_pages": ";".join(
                map(str, sorted(relevant_pages))
            ),
            "retrieved_pages": " | ".join(retrieved_pages),
            "relevant_pages_found_at_5": len(found_at_5),
            "relevant_pages_total": len(relevant_pages),
            "recall@1": scores["recall@1"],
            "recall@3": scores["recall@3"],
            "recall@5": scores["recall@5"],
            "first_relevant_rank": (
                scores["first_relevant_rank"] or ""
            ),
            "reciprocal_rank": scores["reciprocal_rank"],
        })

        print(
            f"[{strategy}/{method}] "
            f"{number}/{len(questions)} "
            f"{question['question_id']}"
        )

    question_count = len(questions)

    metrics = {
        name: total / question_count
        for name, total in metric_totals.items()
    }

    # Keep this explicit label for easy comparison with the first run.
    metrics["page_recall@5"] = metrics["recall@5"]

    return rows, metrics


def main():
    settings = load_settings()
    questions = json.loads(
        QUESTIONS_FILE.read_text(encoding="utf-8")
    )
    papers = settings.papers_directory

    expected_sources = {
        question["source"] for question in questions
    }

    missing = sorted(
        source
        for source in expected_sources
        if not (papers / source).is_file()
    )

    if missing:
        raise FileNotFoundError(
            "Missing evaluation PDFs:\n" + "\n".join(missing)
        )

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_folder = OUTPUT_ROOT / timestamp
    output_folder.mkdir(parents=True, exist_ok=False)

    all_rows = []
    summaries = {}

    # Build each chunking pipeline once, then evaluate all methods.
    for strategy in STRATEGIES:
        print(f"\nBuilding {strategy} pipeline...")

        pipeline = RAGPipeline.from_pdf_directory(
            papers,
            strategy=strategy,
            embedding_model=settings.embedding_model,
            use_semantic=True,
        )

        for method in METHODS:
            print(f"\nEvaluating {strategy}/{method}...")

            rows, metrics = evaluate_configuration(
                pipeline,
                questions,
                strategy,
                method,
            )

            all_rows.extend(rows)
            summaries[f"{strategy}/{method}"] = {
                "questions": len(questions),
                **metrics,
            }

    csv_path = output_folder / "retrieval_results.csv"

    with csv_path.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(all_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(all_rows)

    summary_path = output_folder / "summary.json"

    summary = {
        "questions": len(questions),
        "papers": len(expected_sources),
        "top_k": TOP_K,
        "metrics_unit": (
            "Page-level recall within the top K retrieved chunks; "
            "MRR uses the rank of the first relevant chunk."
        ),
        "embedding_model": settings.embedding_model,
        "metrics": summaries,
    }

    summary_path.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    print("\n=== CORRECTED RETRIEVAL EVALUATION ===")
    print(f"Questions: {len(questions)}")
    print(f"Papers: {len(expected_sources)}")
    print(f"Top K: {TOP_K}")

    print(
        "\nConfiguration"
        "                 R@1     R@3     R@5     MRR"
    )

    for name, values in summaries.items():
        print(
            f"{name:30}"
            f"{values['recall@1']:7.3f}"
            f"{values['recall@3']:8.3f}"
            f"{values['recall@5']:8.3f}"
            f"{values['mrr']:8.3f}"
        )

    print(f"\nCSV results: {csv_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()