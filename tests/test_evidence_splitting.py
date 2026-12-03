"""Regression tests for sentence splitting and evidence flags."""

from src.evaluation.evidence_checker import (
    EvidenceChecker,
    split_into_sentences,
)


def test_page_abbreviation_does_not_split_citation():
    answer = "RAG uses retrieval [rag.pdf, p. 2]. It generates text."

    assert split_into_sentences(answer) == [
        "RAG uses retrieval [rag.pdf, p. 2].",
        "It generates text.",
    ]


def test_citation_after_period_stays_with_its_sentence():
    answer = "First claim. [a.pdf, p. 1] Second claim."

    assert split_into_sentences(answer) == [
        "First claim [a.pdf, p. 1].",
        "Second claim.",
    ]


def test_academic_abbreviations_and_lists():
    answer = "Lewis et al. proposed RAG, e.g. for QA.\n- One\n- Two"

    assert split_into_sentences(answer) == [
        "Lewis et al. proposed RAG, e.g. for QA.", "One", "Two",
    ]


def test_stop_words_alone_do_not_count_as_support():
    result = EvidenceChecker().check_sentence(
        "It is the one that was there.", ["Dense retrieval uses vectors."]
    )

    assert result["status"] == "unsupported"


def test_supported_claim_inside_long_passage():
    passage = (
        "Unrelated discussion of experimental hardware and budgets. " * 20
        + "BM25 is a robust baseline for retrieval."
    )
    result = EvidenceChecker().check_sentence(
        "BM25 is a robust baseline [beir.pdf, p. 1].", [passage]
    )

    assert result["status"] == "supported"
    assert result["evidence_index"] == 0


def test_mismatched_number_is_flagged():
    result = EvidenceChecker().check_sentence(
        "BEIR includes 25 datasets.", ["BEIR includes 18 datasets."]
    )

    assert result["unmatched_numbers"] == ["25"]
