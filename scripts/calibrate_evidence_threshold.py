"""
Estimate how well different evidence thresholds separate claims.

Uses the evaluation dataset: each reference answer is checked against its
own evidence passages (should be supported) and against the evidence of
every question from a DIFFERENT paper (should be unsupported).

This is an easy proxy test. It does not measure subtle errors such as a
wrong detail about the correct paper.

Usage:  python -m scripts.calibrate_evidence_threshold
"""

from src.config import PROJECT_ROOT
from src.evaluation.answer_evaluation import load_questions
from src.evaluation.evidence_checker import EvidenceChecker

THRESHOLDS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)


def collect_scores(questions):
    """Return similarity scores for matching and non-matching pairs."""

    checker = EvidenceChecker()
    matching, unrelated = [], []

    for item in questions:
        for other in questions:
            same_question = item is other

            # Skip other questions about the same paper (ambiguous pairs).
            if not same_question and other["source"] == item["source"]:
                continue

            score = checker.check_sentence(
                item["reference_answer"],
                [e["text"] for e in other["evidence_passages"]],
            )["similarity_score"]

            (matching if same_question else unrelated).append(score)

    return matching, unrelated


def main():
    """Print the share of pairs accepted at each threshold."""

    questions = load_questions(
        PROJECT_ROOT / "data/evaluation/evaluation_questions.json"
    )
    matching, unrelated = collect_scores(questions)

    print(f"Matching pairs: {len(matching)} | Unrelated: {len(unrelated)}")
    print("threshold  matching accepted  unrelated accepted")

    for threshold in THRESHOLDS:
        hit = sum(s >= threshold for s in matching) / len(matching)
        false = sum(s >= threshold for s in unrelated) / len(unrelated)
        print(f"{threshold:>9.2f}  {hit:>17.1%}  {false:>18.1%}")


if __name__ == "__main__":
    main()
