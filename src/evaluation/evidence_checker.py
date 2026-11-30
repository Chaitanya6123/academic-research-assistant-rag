"""
Sentence-level evidence checking.

Compares individual answer sentences against retrieved evidence
passages using TF-IDF cosine similarity.

Limitation: this measures word overlap, not logical entailment. A sentence
can score well while contradicting the source (for example, by adding
"not"), and a faithful paraphrase can score poorly. Treat results as flags
for human review, not as proof.
"""

import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.evaluation.text_utils import extract_numbers
from src.generation.citations import BRACKET_PATTERN

# Abbreviations whose period does not end a sentence.
ABBREVIATIONS = re.compile(
    r"\b(pp?|e\.g|i\.e|et al|fig|figs|eq|vs|cf|sec|dr|no)\.(?=\s)",
    re.IGNORECASE,
)
PERIOD_PLACEHOLDER = "\u0000"


def split_into_sentences(text):
    """
    Split text into sentences.

    Handles abbreviations ("p. 3", "et al."), bracketed citations,
    blank lines, and bulleted or numbered lists.
    """

    text = text.strip()

    if not text:
        return []

    # Hide citations so their periods cannot split a sentence.
    citations = []

    def hide(match):
        citations.append(match.group(0))
        return f"\u0001{len(citations) - 1}\u0001"

    text = BRACKET_PATTERN.sub(hide, text)

    # Move a citation written after the period back inside its sentence.
    text = re.sub(
        r"([.!?])((?:[ \t]*\u0001\d+\u0001)+)",
        r"\2\1",
        text,
    )
    text = ABBREVIATIONS.sub(
        lambda m: m.group(0)[:-1] + PERIOD_PLACEHOLDER, text
    )

    # Split after end punctuation, at blank lines, and before list items.
    pieces = re.split(
        r"(?<=[.!?])\s+|\n\s*\n|\n(?=\s*(?:[-*•]|\d+[.)])\s)",
        text,
    )

    sentences = []

    for piece in pieces:
        piece = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", piece)
        piece = piece.replace(PERIOD_PLACEHOLDER, ".")
        piece = re.sub(
            r"\u0001(\d+)\u0001",
            lambda m: citations[int(m.group(1))],
            piece,
        ).strip()

        if piece:
            sentences.append(piece)

    return sentences


class EvidenceChecker:
    """Check whether answer sentences have matching evidence."""

    def __init__(self, threshold=0.25):
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1.")

        self.threshold = threshold

    def split_sentences(self, answer):
        """Split an answer into individual sentences."""

        if not isinstance(answer, str):
            raise TypeError("Answer must be a string.")

        return split_into_sentences(answer)

    @staticmethod
    def _candidate_spans(passage):
        """
        Return the whole passage plus short spans of one or two sentences.

        Long passages dilute similarity scores, so each claim is also
        compared with smaller pieces of the evidence.
        """

        flat = " ".join(passage.split())
        sentences = split_into_sentences(flat)
        pairs = [" ".join(sentences[i:i + 2]) for i in range(len(sentences) - 1)]

        return [flat] + sentences + pairs

    def check_sentence(self, sentence, evidence_passages):
        """Compare one sentence against available evidence passages."""

        result = {
            "sentence": sentence,
            "status": "unsupported",
            "similarity_score": 0.0,
            "supporting_evidence": None,
            "evidence_index": None,
            "matched_text": None,
            "unmatched_numbers": [],
        }

        if not evidence_passages:
            return result

        if any(
            not isinstance(passage, str) or not passage.strip()
            for passage in evidence_passages
        ):
            raise ValueError("Evidence passages must be non-empty strings.")

        # Citation text is metadata, not part of the claim being checked.
        claim = BRACKET_PATTERN.sub(" ", sentence)

        spans = []
        owners = []

        for index, passage in enumerate(evidence_passages):
            for span in self._candidate_spans(passage):
                spans.append(span)
                owners.append(index)

        try:
            matrix = TfidfVectorizer(stop_words="english").fit_transform(
                [claim] + spans
            )
        except ValueError:
            # Raised when the text contains only stop words or symbols.
            return result

        scores = cosine_similarity(matrix[0:1], matrix[1:])[0]
        best = int(scores.argmax())
        score = min(float(scores[best]), 1.0)
        owner = owners[best]

        result["similarity_score"] = score

        # Numbers absent from the best passage deserve a manual check.
        result["unmatched_numbers"] = sorted(
            extract_numbers(claim) - extract_numbers(evidence_passages[owner])
        )

        if score >= self.threshold and score > 0:
            result.update(
                status="supported",
                supporting_evidence=evidence_passages[owner],
                evidence_index=owner,
                matched_text=spans[best],
            )

        return result

    def check_answer(self, answer, evidence_passages):
        """
        Check every sentence in an answer.

        Returns the original answer and individual sentence results.
        """

        if not isinstance(answer, str):
            raise TypeError("Answer must be a string.")

        if evidence_passages is None:
            evidence_passages = []

        if not isinstance(evidence_passages, list):
            raise TypeError("Evidence passages must be provided as a list.")

        results = [
            self.check_sentence(sentence, evidence_passages)
            for sentence in self.split_sentences(answer)
        ]

        supported = sum(r["status"] == "supported" for r in results)

        return {
            "answer": answer,
            "sentence_results": results,
            "total_sentences": len(results),
            "supported_count": supported,
            "unsupported_count": len(results) - supported
        }
