"""
Citation formatting and source references.

Parses citations written by the LLM, verifies them against the passages
that were actually retrieved, and builds a numbered reference list.

A "verified" citation means the cited file and page were in the retrieved
evidence. It does NOT prove that the passage supports the claim; see
src/evaluation/evidence_checker.py for that separate check.
"""

import re

# Any square-bracket group that mentions a PDF file.
BRACKET_PATTERN = re.compile(r"\[([^\[\]]*\.pdf\b[^\[\]]*)\]", re.IGNORECASE)

# One reference inside a bracket, e.g. "paper.pdf, pp. 2-3".
REFERENCE_PATTERN = re.compile(
    r"^\s*(?:source\s+\d+\s*:\s*)?"
    r"(?P<source>.+?\.pdf)\s*,\s*"
    r"(?:pp?\.|pages?|page\(s\))\s*"
    r"(?P<pages>\d[\d\s,\-–]*(?:and\s+\d+)?)\s*$",
    re.IGNORECASE,
)

# Guards against absurd ranges such as "p. 1-999999".
MAX_RANGE_LENGTH = 200


def parse_page_numbers(text):
    """
    Convert page text such as '2, 4-6' into [2, 4, 5, 6].

    Returns an empty list when the text is malformed.
    """

    pages = set()
    cleaned = text.replace("–", "-").replace("and", ",")

    for part in cleaned.split(","):
        part = part.strip()

        if not part:
            continue

        match = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", part)

        if not match:
            return []

        start = int(match.group(1))
        end = int(match.group(2) or start)

        if end < start or end - start > MAX_RANGE_LENGTH:
            return []

        pages.update(range(start, end + 1))

    return sorted(pages)


def format_citation(source, page_numbers):
    """Create the project's standard citation: [file.pdf, p. 2, 3]."""

    pages = ", ".join(str(page) for page in page_numbers) or "unknown"
    return f"[{source}, p. {pages}]"


def _split_bracket(content):
    """Parse every reference found inside one pair of square brackets."""

    references = []

    # Semicolons separate multiple papers within a single bracket.
    for part in content.split(";"):
        match = REFERENCE_PATTERN.match(part)
        pages = parse_page_numbers(match.group("pages")) if match else []

        references.append({
            "raw": part.strip(),
            "source": match.group("source").strip() if match else None,
            "page_numbers": pages,
        })

    return references


def extract_citations(answer):
    """Return every citation in an answer, in order of appearance."""

    return [
        reference
        for match in BRACKET_PATTERN.finditer(answer or "")
        for reference in _split_bracket(match.group(1))
    ]


def _retrieved_pages(chunks):
    """Map lower-cased filename -> (original name, retrieved pages)."""

    pages_by_source = {}

    for chunk in chunks:
        name = chunk.get("source", "Unknown source")
        _, pages = pages_by_source.setdefault(name.lower(), (name, set()))
        pages.update(chunk.get("page_numbers") or [])

    return pages_by_source


def _verify(reference, pages_by_source):
    """Label one parsed citation against the retrieved evidence."""

    if not reference["source"] or not reference["page_numbers"]:
        return {**reference, "status": "unparseable"}

    entry = pages_by_source.get(reference["source"].lower())

    if entry is None:
        return {**reference, "status": "unknown_source"}

    name, available = entry
    status = (
        "verified"
        if set(reference["page_numbers"]) <= available
        else "page_not_retrieved"
    )

    return {**reference, "source": name, "status": status}


def analyze_citations(answer, chunks):
    """
    Verify citations and number the references.

    Returns a dictionary with:
        citations        every citation with its verification status
        references       unique verified references, numbered from 1
        formatted_answer answer with verified citations shown as [n]
        invalid_count    number of citations that failed verification
    """

    answer = answer or ""
    pages_by_source = _retrieved_pages(chunks)
    citations = []
    references = []
    numbers = {}

    def replace(match):
        """Swap one bracket for numbered markers or a visible warning."""

        labels = []

        for parsed in _split_bracket(match.group(1)):
            citation = _verify(parsed, pages_by_source)

            if citation["status"] == "verified":
                key = (citation["source"], tuple(citation["page_numbers"]))

                if key not in numbers:
                    numbers[key] = len(references) + 1
                    references.append({
                        "number": numbers[key],
                        "source": citation["source"],
                        "page_numbers": citation["page_numbers"],
                        "label": format_citation(
                            citation["source"], citation["page_numbers"]
                        ),
                    })

                citation["number"] = numbers[key]
                labels.append(f"[{numbers[key]}]")
            else:
                # Keep failed citations visible rather than hiding them.
                labels.append(f"[unverified: {citation['raw']}]")

            citations.append(citation)

        return "".join(labels)

    formatted = BRACKET_PATTERN.sub(replace, answer)

    return {
        "citations": citations,
        "references": references,
        "formatted_answer": formatted,
        "invalid_count": sum(c["status"] != "verified" for c in citations),
    }
