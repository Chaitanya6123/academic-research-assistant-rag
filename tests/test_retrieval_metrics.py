
"""Tests for retrieval evaluation metrics."""

import pytest

from src.evaluation.retrieval_metrics import (
    recall_at_k,
    reciprocal_rank,
    mean_reciprocal_rank,
    evaluate_retrieval
)


def test_recall_at_k():
    retrieved = ["C", "A", "D", "B"]
    relevant = ["A", "B"]

    assert recall_at_k(retrieved, relevant, k=1) == 0.0
    assert recall_at_k(retrieved, relevant, k=3) == 0.5
    assert recall_at_k(retrieved, relevant, k=5) == 1.0


def test_recall_at_k_with_no_relevant_results():
    assert recall_at_k(["A", "B"], [], k=2) == 0.0


def test_recall_at_k_with_duplicate_ids():
    retrieved = ["A", "A", "B"]
    relevant = ["A", "B"]

    assert recall_at_k(retrieved, relevant, k=2) == 0.5


def test_recall_at_k_rejects_invalid_k():
    with pytest.raises(ValueError):
        recall_at_k(["A"], ["A"], k=0)


def test_reciprocal_rank():
    retrieved = ["C", "A", "D", "B"]
    relevant = ["A", "B"]

    assert reciprocal_rank(retrieved, relevant) == 0.5


def test_reciprocal_rank_when_no_match():
    assert reciprocal_rank(["A", "B"], ["C"]) == 0.0


def test_mean_reciprocal_rank():
    retrieved_results = [
        ["A", "B", "C"],
        ["C", "B", "A"],
        ["D", "E", "F"]
    ]

    relevant_ids = [
        ["A"],
        ["A", "B"],
        ["C"]
    ]

    # Reciprocal ranks: 1, 1/3, and 0.
    # Reciprocal ranks: 1, 1/2, and 0.
    expected = (1.0 + 0.5 + 0.0) / 3

    assert mean_reciprocal_rank(
        retrieved_results,
        relevant_ids
    ) == pytest.approx(expected)


def test_mean_reciprocal_rank_rejects_mismatched_inputs():
    with pytest.raises(ValueError):
        mean_reciprocal_rank([["A"]], [])


def test_evaluate_retrieval():
    retrieved_results = [
        ["A", "B", "C"],
        ["C", "B", "A"]
    ]

    relevant_ids = [
        ["A", "C"],
        ["A"]
    ]

    results = evaluate_retrieval(
        retrieved_results,
        relevant_ids,
        k_values=[1, 2, 3]
    )

    assert results["recall@1"] == pytest.approx(0.25)
    assert results["recall@2"] == pytest.approx(0.25)
    assert results["recall@3"] == pytest.approx(1.0)
    assert results["mrr"] == pytest.approx(2 / 3)


def test_evaluate_retrieval_with_empty_inputs():
    results = evaluate_retrieval([], [])

    assert results == {
        "recall@1": 0.0,
        "recall@3": 0.0,
        "recall@5": 0.0,
        "mrr": 0.0
    }


def test_evaluate_retrieval_rejects_invalid_k():
    with pytest.raises(ValueError):
        evaluate_retrieval([["A"]], [["A"]], k_values=[1, 0])


def test_evaluate_retrieval_rejects_mismatched_inputs():
    with pytest.raises(ValueError):
        evaluate_retrieval([["A"]], [])
