
"""Tests for sentence-level evidence checking."""

import pytest

from src.evaluation.evidence_checker import EvidenceChecker


@pytest.fixture
def checker():
    return EvidenceChecker(threshold=0.15)


def test_split_sentences(checker):
    answer = "RAG combines retrieval and generation. It uses external documents!"

    sentences = checker.split_sentences(answer)

    assert sentences == [
        "RAG combines retrieval and generation.",
        "It uses external documents!"
    ]


def test_split_empty_answer(checker):
    assert checker.split_sentences("") == []


def test_split_whitespace_answer(checker):
    assert checker.split_sentences("   ") == []


def test_split_sentences_rejects_non_string(checker):
    with pytest.raises(TypeError):
        checker.split_sentences(None)


def test_supported_sentence(checker):
    sentence = "Dense retrieval uses neural networks to find relevant passages."

    evidence = [
        "Dense retrieval uses neural networks to retrieve relevant passages."
    ]

    result = checker.check_sentence(sentence, evidence)

    assert result["status"] == "supported"
    assert result["similarity_score"] >= checker.threshold
    assert result["supporting_evidence"] == evidence[0]


def test_unsupported_sentence(checker):
    sentence = "The experiment was conducted on the planet Mars."

    evidence = [
        "Dense retrieval uses neural networks to retrieve relevant passages."
    ]

    result = checker.check_sentence(sentence, evidence)

    assert result["status"] == "unsupported"
    assert result["similarity_score"] < checker.threshold
    assert result["supporting_evidence"] is None


def test_sentence_without_evidence(checker):
    result = checker.check_sentence("RAG uses retrieved documents.", [])

    assert result["status"] == "unsupported"
    assert result["similarity_score"] == 0.0
    assert result["supporting_evidence"] is None


def test_check_answer(checker):
    answer = (
        "Dense retrieval uses neural networks. "
        "The experiment was conducted on Mars."
    )

    evidence = [
        "Dense retrieval uses neural networks to retrieve relevant passages."
    ]

    result = checker.check_answer(answer, evidence)

    assert result["answer"] == answer
    assert result["total_sentences"] == 2
    assert result["supported_count"] == 1
    assert result["unsupported_count"] == 1
    assert result["sentence_results"][0]["status"] == "supported"
    assert result["sentence_results"][1]["status"] == "unsupported"


def test_check_empty_answer(checker):
    result = checker.check_answer("", [])

    assert result["total_sentences"] == 0
    assert result["supported_count"] == 0
    assert result["unsupported_count"] == 0
    assert result["sentence_results"] == []


def test_check_answer_without_evidence(checker):
    result = checker.check_answer(
        "RAG uses retrieval. It also generates answers.",
        []
    )

    assert result["supported_count"] == 0
    assert result["unsupported_count"] == 2


def test_check_answer_rejects_invalid_evidence(checker):
    with pytest.raises(TypeError):
        checker.check_answer("RAG uses retrieval.", "not a list")


def test_check_sentence_rejects_invalid_evidence(checker):
    with pytest.raises(ValueError):
        checker.check_sentence("RAG uses retrieval.", ["", "valid evidence"])


def test_invalid_threshold():
    with pytest.raises(ValueError):
        EvidenceChecker(threshold=1.5)
