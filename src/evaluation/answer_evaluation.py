"""
Answer accuracy and citation-support evaluation.

Computes automatic indicators for each generated answer and averages them
per retrieval method. These are screening measures: final correctness and
citation support should be scored by a person (see the manual_* columns).
"""

import json
from collections import Counter
from pathlib import Path

from src.evaluation.text_utils import content_tokens

REQUIRED_FIELDS = (
    "question_id", "question", "reference_answer", "source", "relevant_pages",
)

# Metrics averaged in the summary table.
METRIC_NAMES = (
    "answer_f1",
    "cited_gold_source",
    "cited_gold_page",
    "citation_validity",
    "citation_coverage",
    "supported_sentence_rate",
    "elapsed_seconds",
)

MANUAL_COLUMNS = ("manual_correctness", "manual_citation_support")
ALLOWED_MANUAL_SCORES = {0.0, 0.5, 1.0}


def load_questions(path):
    """Load the evaluation dataset and confirm required fields exist."""

    with Path(path).open("r", encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list) or not questions:
        raise ValueError("The evaluation file must contain a list of questions.")

    for number, item in enumerate(questions, start=1):
        missing = [field for field in REQUIRED_FIELDS if field not in item]

        if missing:
            raise ValueError(f"Question {number} is missing: {missing}")

    return questions


def token_f1(answer, reference):
    """Word-overlap F1 between an answer and the reference answer."""

    predicted = Counter(content_tokens(answer))
    expected = Counter(content_tokens(reference))
    overlap = sum((predicted & expected).values())

    if not overlap:
        return 0.0

    precision = overlap / sum(predicted.values())
    recall = overlap / sum(expected.values())

    return 2 * precision * recall / (precision + recall)


def score_answer(question, result):
    """Calculate the automatic metrics for one pipeline result."""

    # Remove citations before comparing wording with the reference.
    answer_text = result["answer"]

    for citation in result["citations"]:
        answer_text = answer_text.replace(citation["raw"], " ")

    verified = [c for c in result["citations"] if c["status"] == "verified"]
    gold = [c for c in verified if c["source"] == question["source"]]
    gold_pages = set(question["relevant_pages"])

    scores = {
        "abstained": result["abstained"],
        "answer_f1": token_f1(answer_text, question["reference_answer"]),
        "cited_gold_source": float(bool(gold)),
        "cited_gold_page": float(any(
            gold_pages & set(c["page_numbers"]) for c in gold
        )),
        # Undefined (None) when the answer contains no citations.
        "citation_validity": (
            len(verified) / len(result["citations"])
            if result["citations"] else None
        ),
        "citation_coverage": None,
        "supported_sentence_rate": None,
        "elapsed_seconds": result["elapsed_seconds"],
    }

    check = result["evidence_check"]

    if check and check["total_sentences"]:
        sentences = check["sentence_results"]
        cited = sum(".pdf" in s["sentence"].lower() for s in sentences)
        scores["citation_coverage"] = cited / len(sentences)
        scores["supported_sentence_rate"] = (
            check["supported_count"] / len(sentences)
        )

    return scores


def evaluate_methods(pipeline, generator, questions, methods, top_k=5,
                     progress=None):
    """
    Run every question through each retrieval method.

    A failed question is recorded with its error instead of stopping
    the whole experiment.
    """

    rows = []

    for method in methods:
        for question in questions:
            row = {
                "method": method,
                "question_id": question["question_id"],
                "question": question["question"],
                "reference_answer": question["reference_answer"],
                "gold_source": question["source"],
                "gold_pages": question["relevant_pages"],
                "answer": "",
                "retrieved": "",
                "error": "",
            }

            try:
                result = pipeline.ask(
                    question["question"], generator, method, top_k
                )
                row.update(score_answer(question, result))
                row["answer"] = result["answer"]
                row["retrieved"] = "; ".join(
                    f"{p.get('source')} p.{p.get('page_numbers')}"
                    for p in result["passages"]
                )
            except Exception as error:  # keep the remaining questions running
                row["error"] = f"{type(error).__name__}: {error}"

            # Left blank for human reviewers: 0, 0.5, or 1.
            row.update({column: "" for column in MANUAL_COLUMNS})
            rows.append(row)

            if progress:
                progress(row)

    return rows


def _mean(values):
    """Average the available values, or None when there are none."""

    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def summarize(rows):
    """Average metrics for each retrieval method."""

    summary = {}

    for method in dict.fromkeys(row["method"] for row in rows):
        group = [row for row in rows if row["method"] == method]
        completed = [row for row in group if not row["error"]]

        summary[method] = {
            "questions": len(group),
            "completed": len(completed),
            "errors": len(group) - len(completed),
            "abstention_rate": _mean(
                [float(row["abstained"]) for row in completed]
            ),
            **{
                name: _mean([row.get(name) for row in completed])
                for name in METRIC_NAMES
            },
        }

    return summary


def summarize_manual_scores(rows):
    """Average the human scores that have been filled into a results CSV."""

    summary = {}

    for method in dict.fromkeys(row["method"] for row in rows):
        group = [row for row in rows if row["method"] == method]
        entry = {"questions": len(group)}

        for column in MANUAL_COLUMNS:
            scores = []

            for row in group:
                raw = str(row.get(column, "")).strip()

                if not raw:
                    continue

                try:
                    value = float(raw)
                except ValueError:
                    value = None

                if value not in ALLOWED_MANUAL_SCORES:
                    raise ValueError(
                        f"{row['question_id']} ({method}): {column} must be "
                        f"0, 0.5, or 1, got {raw!r}."
                    )

                scores.append(value)

            entry[column] = _mean(scores)
            entry[f"{column}_scored"] = len(scores)

        summary[method] = entry

    return summary


def to_markdown_table(summary):
    """Format a per-method summary as a Markdown comparison table."""

    methods = list(summary)

    if not methods:
        return "No results."

    lines = [
        "| Metric | " + " | ".join(m.title() for m in methods) + " |",
        "|---" * (len(methods) + 1) + "|",
    ]

    for name in summary[methods[0]]:
        cells = []

        for method in methods:
            value = summary[method][name]

            if value is None:
                cells.append("n/a")
            elif isinstance(value, float):
                cells.append(f"{value:.3f}")
            else:
                cells.append(str(value))

        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    return "\n".join(lines)
