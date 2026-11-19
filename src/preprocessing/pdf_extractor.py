import json
"""
PDF text extraction module.

Extracts text from academic PDF documents while preserving
page numbers and basic document metadata.
"""

from pathlib import Path
import pymupdf


def extract_pdf(pdf_path):
    """
    Extract text from a PDF file.

    Args:
        pdf_path: Path to the PDF document.

    Returns:
        A dictionary containing the filename and extracted pages.
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("The supplied file must be a PDF.")

    extracted_document = {
        "filename": pdf_path.name,
        "total_pages": 0,
        "pages": []
    }

    # Open the PDF using PyMuPDF.
    with pymupdf.open(pdf_path) as document:
        extracted_document["total_pages"] = len(document)

        # Extract text one page at a time to preserve page references.
        for page_number, page in enumerate(document, start=1):
            page_text = page.get_text("text").strip()

            extracted_document["pages"].append({
                "page_number": page_number,
                "text": page_text
            })

    # Warn if the document has no extractable text.
    if not any(page["text"] for page in extracted_document["pages"]):
        print(f"Warning: No extractable text found in {pdf_path.name}")

    return extracted_document


def extract_directory(input_directory):
    """
    Extract text from every PDF in a directory.

    Individual PDF failures are reported without stopping
    the processing of other documents.
    """

    input_directory = Path(input_directory)

    if not input_directory.is_dir():
        raise NotADirectoryError(
            f"Directory not found: {input_directory}"
        )

    extracted_documents = []

    for pdf_path in sorted(input_directory.glob("*.pdf")):
        try:
            extracted_documents.append(extract_pdf(pdf_path))
            print(f"Extracted: {pdf_path.name}")

        except Exception as error:
            print(f"Failed to extract {pdf_path.name}: {error}")

    return extracted_documents


def save_extracted_documents(documents, output_path):
    """
    Save extracted PDF documents as a JSON file.

    Args:
        documents: List of extracted document dictionaries.
        output_path: Destination path for the JSON file.
    """

    output_path = Path(output_path)

    # Create the output directory if it does not exist.
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save the extracted documents in readable JSON format.
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(
            documents,
            output_file,
            indent=4,
            ensure_ascii=False
        )

    print(f"Saved extracted documents to: {output_path}")

