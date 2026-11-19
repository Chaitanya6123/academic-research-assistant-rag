
"""
Tests for the text chunking module.
"""

import pytest

from src.preprocessing.text_chunker import (
    load_extracted_documents,
    fixed_size_chunking,
    section_based_chunking,
    save_chunks
)


@pytest.fixture
def sample_documents():
    """Provide sample academic documents for testing."""

    return [
        {
            "filename": "paper1.pdf",
            "total_pages": 2,
            "pages": [
                {
                    "page_number": 1,
                    "text": (
                        "Abstract\n"
                        "This paper studies retrieval systems.\n"
                        "Introduction\n"
                        "Retrieval is important."
                    )
                },
                {
                    "page_number": 2,
                    "text": (
                        "Methods\n"
                        "We compare three retrieval methods.\n"
                        "Results\n"
                        "The hybrid method performs well."
                    )
                }
            ]
        }
    ]


def test_fixed_size_chunking_preserves_metadata(sample_documents):
    """Verify that fixed-size chunks retain source and page information."""

    chunks = fixed_size_chunking(
        sample_documents,
        chunk_size=30,
        overlap=5
    )

    assert len(chunks) > 0
    assert chunks[0]["source"] == "paper1.pdf"
    assert chunks[0]["page_numbers"] == [1]
    assert chunks[0]["strategy"] == "fixed_size"


def test_fixed_size_chunking_uses_overlap():
    """Verify that consecutive chunks share overlapping text."""

    documents = [
        {
            "filename": "paper.pdf",
            "pages": [
                {"page_number": 1, "text": "ABCDEFGHIJ"}
            ]
        }
    ]

    chunks = fixed_size_chunking(
        documents,
        chunk_size=6,
        overlap=2
    )

    assert chunks[0]["text"] == "ABCDEF"
    assert chunks[1]["text"] == "EFGHIJ"


def test_fixed_size_chunking_rejects_invalid_settings(sample_documents):
    """Verify that invalid chunk sizes and overlaps raise errors."""

    with pytest.raises(ValueError):
        fixed_size_chunking(sample_documents, chunk_size=0)

    with pytest.raises(ValueError):
        fixed_size_chunking(sample_documents, chunk_size=10, overlap=10)


def test_section_chunking_detects_headings(sample_documents):
    """Verify that academic section headings are detected."""

    chunks = section_based_chunking(sample_documents)

    sections = [chunk["section"] for chunk in chunks]

    assert "Abstract" in sections
    assert "Introduction" in sections
    assert "Methods" in sections
    assert "Results" in sections


def test_section_chunking_preserves_page_numbers(sample_documents):
    """Verify that section chunks retain their source page numbers."""

    chunks = section_based_chunking(sample_documents)

    methods_chunk = next(
        chunk for chunk in chunks
        if chunk["section"] == "Methods"
    )

    assert methods_chunk["source"] == "paper1.pdf"
    assert methods_chunk["page_numbers"] == [2]
    assert methods_chunk["strategy"] == "section_based"


def test_empty_pages_are_skipped():
    """Verify that empty page text does not create chunks."""

    documents = [
        {
            "filename": "empty.pdf",
            "pages": [
                {"page_number": 1, "text": ""},
                {"page_number": 2, "text": "   "}
            ]
        }
    ]

    assert fixed_size_chunking(documents) == []
    assert section_based_chunking(documents) == []


def test_load_missing_json_raises_error():
    """Verify that missing JSON files raise FileNotFoundError."""

    with pytest.raises(FileNotFoundError):
        load_extracted_documents("missing_papers.json")


def test_save_chunks_creates_json(tmp_path, sample_documents):
    """Verify that generated chunks can be saved as JSON."""

    chunks = fixed_size_chunking(sample_documents)
    output_path = tmp_path / "processed" / "chunks.json"

    save_chunks(chunks, output_path)

    assert output_path.exists()
    assert output_path.stat().st_size > 0
