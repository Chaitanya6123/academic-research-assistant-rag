"""Tests for citation parsing, verification, and formatting."""

import pytest

from src.generation.citations import (
    analyze_citations,
    extract_citations,
    format_citation,
    parse_page_numbers,
)

CHUNKS = [
    {"source": "rag.pdf", "page_numbers": [2, 3], "text": "a"},
    {"source": "dpr.pdf", "page_numbers": [4], "text": "b"},
]


@pytest.mark.parametrize("text, expected", [
    ("2", [2]),
    ("2, 3", [2, 3]),
    ("2-4", [2, 3, 4]),
    ("2–3 and 5", [2, 3, 5]),
    ("4-2", []),
    ("1-999999", []),
    ("abc", []),
])
def test_parse_page_numbers(text, expected):
    assert parse_page_numbers(text) == expected


def test_format_citation():
    assert format_citation("rag.pdf", [2, 3]) == "[rag.pdf, p. 2, 3]"


def test_multiple_papers_in_one_bracket():
    citations = extract_citations("Claim [rag.pdf, p. 2; dpr.pdf, p. 4].")

    assert [c["source"] for c in citations] == ["rag.pdf", "dpr.pdf"]


def test_verified_citations_are_numbered_and_reused():
    result = analyze_citations(
        "A [rag.pdf, p. 2]. B [dpr.pdf, p. 4]. C [rag.pdf, p. 2].", CHUNKS
    )

    assert result["formatted_answer"] == "A [1]. B [2]. C [1]."
    assert len(result["references"]) == 2
    assert result["invalid_count"] == 0


@pytest.mark.parametrize("citation, status", [
    ("[invented.pdf, p. 1]", "unknown_source"),
    ("[rag.pdf, p. 9]", "page_not_retrieved"),
    ("[rag.pdf]", "unparseable"),
])
def test_invalid_citations_stay_visible(citation, status):
    result = analyze_citations(f"Claim {citation}.", CHUNKS)

    assert result["citations"][0]["status"] == status
    assert "[unverified:" in result["formatted_answer"]
    assert result["references"] == []


def test_non_citation_brackets_are_untouched():
    result = analyze_citations("Prior work [12] is relevant.", CHUNKS)

    assert result["citations"] == []
    assert result["formatted_answer"] == "Prior work [12] is relevant."


def test_source_label_and_case_are_tolerated():
    result = analyze_citations("A [Source 1: RAG.pdf, page 3].", CHUNKS)

    assert result["citations"][0]["status"] == "verified"
    assert result["citations"][0]["source"] == "rag.pdf"
