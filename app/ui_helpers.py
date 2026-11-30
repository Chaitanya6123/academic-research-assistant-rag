"""
Interface helpers that do not depend on Streamlit.

Kept separate from the page layout so they can be unit tested.
"""

import hashlib
import re
from pathlib import Path

from src.generation.prompts import format_page_numbers

# Characters with special meaning in Streamlit Markdown.
MARKDOWN_SPECIALS = re.compile(r"([\\`*_{}\[\]<>#!|$~:])")

SCORE_FIELDS = {
    "keyword": ("retrieval_score", "TF-IDF similarity"),
    "semantic": ("similarity_score", "Cosine similarity"),
    "hybrid": ("hybrid_score", "Rank fusion score"),
}

CITATION_STATUS_LABELS = {
    "unknown_source": "paper was not among the retrieved passages",
    "page_not_retrieved": "page was not among the retrieved passages",
    "unparseable": "citation format could not be read",
}


def escape_markdown(text):
    """
    Show untrusted text literally.

    Model output and PDF text could otherwise inject links, images,
    or formatting into the page.
    """

    return MARKDOWN_SPECIALS.sub(r"\\\1", text)


def safe_pdf_name(filename):
    """Strip folders and unusual characters from an uploaded filename."""

    name = Path(filename.replace("\\", "/")).name
    stem = re.sub(r"[^A-Za-z0-9._ -]+", "_", Path(name).stem).strip(" .")

    return f"{stem or 'paper'}.pdf"


def save_uploads(files, upload_root):
    """
    Save uploaded PDFs into a folder unique to this set of files.

    Args:
        files: List of (filename, bytes) pairs.
        upload_root: Parent folder for upload sets.
    """

    digest = hashlib.sha256()
    prepared = {}

    for filename, data in sorted(files, key=lambda item: item[0]):
        name = safe_pdf_name(filename)
        stem = name[:-4]
        counter = 2

        # Two different uploads may share a cleaned filename.
        while name in prepared:
            name = f"{stem}_{counter}.pdf"
            counter += 1

        prepared[name] = data
        digest.update(name.encode() + hashlib.sha256(data).digest())

    folder = Path(upload_root) / digest.hexdigest()[:16]
    folder.mkdir(parents=True, exist_ok=True)

    for name, data in prepared.items():
        (folder / name).write_bytes(data)

    return folder


def directory_signature(directory):
    """Fingerprint a folder so the index rebuilds when papers change."""

    directory = Path(directory)

    if not directory.is_dir():
        return ()

    return tuple(
        (path.name, path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(directory.glob("*.pdf"))
    )


def passage_score(passage, method):
    """Return a readable label for the passage's retrieval score."""

    field, label = SCORE_FIELDS[method]
    value = passage.get(field)

    return f"{label}: {value:.4f}" if value is not None else ""


def cited_chunk_numbers(result):
    """Positions (from 1) of passages matched by a verified citation."""

    cited = set()

    for position, passage in enumerate(result["passages"], start=1):
        for reference in result["references"]:
            if (
                reference["source"] == passage.get("source")
                and set(reference["page_numbers"])
                & set(passage.get("page_numbers", []))
            ):
                cited.add(position)

    return cited


def build_report(result):
    """Create a downloadable Markdown record of one question and answer."""

    lines = [
        "# Research Answer",
        "",
        f"**Question:** {result['question']}",
        "",
        f"**Model:** {result['model']}  ",
        f"**Retrieval method:** {result['retrieval_method']}",
        "",
        "## Answer",
        "",
        result["formatted_answer"],
        "",
        "## References",
        "",
    ]
    lines += [
        f"{r['number']}. {r['source']}, page(s) "
        f"{format_page_numbers(r['page_numbers'])}"
        for r in result["references"]
    ] or ["No verified citations."]

    check = result["evidence_check"]

    if check:
        lines += ["", "## Evidence check (word-overlap heuristic)", ""]
        lines += [
            f"- **{s['status']}** ({s['similarity_score']:.2f}): "
            f"{s['sentence']}"
            for s in check["sentence_results"]
        ]

    lines += ["", "## Retrieved passages", ""]

    for number, passage in enumerate(result["passages"], start=1):
        # Indented block keeps PDF text from being read as Markdown.
        body = "\n".join(
            f"    {line}" for line in passage["text"].splitlines()
        )
        lines += [
            f"### Passage {number}: {passage.get('source')}, page(s) "
            f"{format_page_numbers(passage.get('page_numbers'))}",
            "",
            body,
            "",
        ]

    return "\n".join(lines)
