
"""
Tests for the PDF text extraction module.
"""
import json
import pymupdf
import pytest
from src.preprocessing.pdf_extractor import (
    extract_pdf,
    extract_directory,
    save_extracted_documents
)



def create_test_pdf(file_path, pages):
    """Create a small PDF for testing extraction."""

    document = pymupdf.open()

    for page_text in pages:
        page = document.new_page()
        page.insert_text((72, 72), page_text)

    document.save(file_path)
    document.close()


def test_extract_pdf_preserves_page_numbers(tmp_path):
    """Verify that text and page numbers are extracted correctly."""

    pdf_path = tmp_path / "sample.pdf"

    create_test_pdf(pdf_path, [
        "This is the first page.",
        "This is the second page."
    ])

    result = extract_pdf(pdf_path)

    assert result["filename"] == "sample.pdf"
    assert result["total_pages"] == 2
    assert result["pages"][0]["page_number"] == 1
    assert result["pages"][1]["page_number"] == 2
    assert "first page" in result["pages"][0]["text"]
    assert "second page" in result["pages"][1]["text"]


def test_extract_pdf_missing_file():
    """Verify that missing PDFs raise FileNotFoundError."""

    with pytest.raises(FileNotFoundError):
        extract_pdf("missing_document.pdf")


def test_extract_pdf_invalid_extension(tmp_path):
    """Verify that non-PDF files are rejected."""

    text_file = tmp_path / "document.txt"
    text_file.write_text("This is not a PDF.")

    with pytest.raises(ValueError):
        extract_pdf(text_file)


def test_extract_directory(tmp_path):
    """Verify that multiple PDFs can be extracted from a directory."""

    create_test_pdf(tmp_path / "paper1.pdf", ["First research paper."])
    create_test_pdf(tmp_path / "paper2.pdf", ["Second research paper."])

    results = extract_directory(tmp_path)

    assert len(results) == 2
    assert results[0]["filename"] == "paper1.pdf"
    assert results[1]["filename"] == "paper2.pdf"


def test_save_extracted_documents(tmp_path):
    """Verify that extracted documents are saved as valid JSON."""

    create_test_pdf(tmp_path / "paper.pdf", [
        "Academic research paper content."
    ])

    documents = extract_directory(tmp_path)
    output_path = tmp_path / "processed" / "papers.json"

    save_extracted_documents(documents, output_path)

    assert output_path.exists()

    with output_path.open("r", encoding="utf-8") as file:
        saved_data = json.load(file)

    assert len(saved_data) == 1
    assert saved_data[0]["filename"] == "paper.pdf"
    assert saved_data[0]["pages"][0]["page_number"] == 1
    assert "Academic research paper content." in saved_data[0]["pages"][0]["text"]

