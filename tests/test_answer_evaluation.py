"""Tests for answer metrics, manual scoring, and the evaluation script."""

import csv

import pymupdf
import pytest

from scripts.run_answer_evaluation import main, spreadsheet_safe
from src.config import PROJECT_ROOT
from src.evaluation.answer_evaluation import (
    load_questions,
    score_answer,
    summarize,
    summarize_manual_scores,
    token_f1,
)

DATASET = PROJECT_ROOT / "data/evaluation/evaluation_questions.json"


def test_project_dataset_loads():
    assert load_questions(DATASET)


def test_token_f1_bounds():
    assert token_f1("BM25 baseline", "BM25 baseline") == pytest.approx(1.0)
    assert token_f1("images", "BM25 baseline") == 0.0
    assert token_f1("", "BM25") == 0.0


def test_score_answer_separates_wrong_page():
    question = {
        "source": "a.pdf", "relevant_pages": [1], "reference_answer": "x",
    }
    result = {
        "answer": "x [a.pdf, p. 2].",
        "citations": [{
            "raw": "a.pdf, p. 2", "source": "a.pdf",
            "page_numbers": [2], "status": "verified",
        }],
        "abstained": False,
        "evidence_check": None,
        "elapsed_seconds": 0.1,
    }

    scores = score_answer(question, result)

    assert scores["cited_gold_source"] == 1.0
    assert scores["cited_gold_page"] == 0.0
    assert scores["citation_coverage"] is None


def test_summary_counts_errors_separately():
    summary = summarize([{"method": "keyword", "error": "boom"}])

    assert summary["keyword"]["errors"] == 1
    assert summary["keyword"]["answer_f1"] is None


def test_manual_scores_validated():
    row = {"method": "hybrid", "question_id": "Q1",
           "manual_correctness": "0.5", "manual_citation_support": ""}

    summary = summarize_manual_scores([row])

    assert summary["hybrid"]["manual_correctness"] == 0.5
    assert summary["hybrid"]["manual_citation_support"] is None

    with pytest.raises(ValueError):
        summarize_manual_scores([{**row, "manual_correctness": "7"}])


def test_spreadsheet_safe():
    assert spreadsheet_safe("=1+1") == "'=1+1"
    assert spreadsheet_safe(0.5) == 0.5


def test_script_stops_when_papers_are_missing(tmp_path, capsys):
    code = main(["--papers", str(tmp_path), "--limit", "1"])

    assert code == 1
    assert "Missing papers" in capsys.readouterr().out


def test_script_offline_run_writes_results(tmp_path):
    question = load_questions(DATASET)[0]

    with pymupdf.open() as document:
        document.new_page().insert_textbox(
            (50, 50, 550, 780), question["evidence_passages"][0]["text"]
        )
        document.save(tmp_path / question["source"])

    code = main([
        "--papers", str(tmp_path), "--limit", "1", "--offline",
        "--methods", "keyword", "--output", str(tmp_path / "out"),
    ])
    (results,) = (tmp_path / "out").glob("*/results.csv")

    with results.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    assert code == 0
    assert rows[0]["cited_gold_page"] == "1.0"
    assert "OFFLINE" in (results.parent / "summary.md").read_text("utf-8")
