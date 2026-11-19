
"""
Text chunking module.

Converts extracted academic paper text into smaller pieces
for embedding and retrieval. Supports fixed-size and
section-based chunking.
"""

import json
import re
from pathlib import Path


def load_extracted_documents(json_path):
    """Load extracted documents from the PDF extraction JSON file."""

    json_path = Path(json_path)

    if not json_path.exists():
        raise FileNotFoundError(f"JSON file not found: {json_path}")

    with json_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def fixed_size_chunking(documents, chunk_size=1000, overlap=200):
    """
    Split page text into fixed-size character chunks.

    Each chunk keeps its source filename and page number.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be non-negative and smaller than chunk size.")

    chunks = []
    chunk_number = 0
    step = chunk_size - overlap

    for document in documents:
        for page in document.get("pages", []):
            text = page.get("text", "").strip()

            if not text:
                continue

            for start in range(0, len(text), step):
                chunk_text = text[start:start + chunk_size]

                if not chunk_text:
                    continue

                chunks.append({
                    "chunk_id": f"chunk_{chunk_number}",
                    "source": document["filename"],
                    "page_numbers": [page["page_number"]],
                    "text": chunk_text,
                    "strategy": "fixed_size"
                })

                chunk_number += 1

    return chunks



def section_based_chunking(documents):
    """
    Split document text using common academic section headings.
    Preserves page numbers, including when multiple sections
    appear on the same page.
    """

    heading_pattern = re.compile(
        r"^\s*(abstract|introduction|background|related work|"
        r"methodology|methods|experiments|results|discussion|"
        r"conclusion|references)\s*$",
        re.IGNORECASE
    )

    chunks = []
    chunk_number = 0

    for document in documents:
        current_section = "Beginning"
        section_lines = []
        section_pages = []

        def save_section():
            nonlocal chunk_number

            text = "\n".join(section_lines).strip()

            if text:
                chunks.append({
                    "chunk_id": f"chunk_{chunk_number}",
                    "source": document["filename"],
                    "page_numbers": sorted(set(section_pages)),
                    "section": current_section,
                    "text": text,
                    "strategy": "section_based"
                })
                chunk_number += 1

        for page in document.get("pages", []):
            page_text = page.get("text", "")

            for line in page_text.splitlines():
                match = heading_pattern.match(line.strip())

                if match:
                    save_section()
                    section_lines = []
                    section_pages = []
                    current_section = match.group(1).title()

                elif line.strip():
                    section_lines.append(line)
                    section_pages.append(page["page_number"])

        save_section()

    return chunks



def save_chunks(chunks, output_path):
    """Save generated chunks as JSON."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=4, ensure_ascii=False)

    print(f"Saved {len(chunks)} chunks to: {output_path}")
