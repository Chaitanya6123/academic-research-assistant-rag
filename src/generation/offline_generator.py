"""
Offline preview generator.

Builds a simple extractive "answer" by quoting the retrieved sentences
that share the most words with the question. It uses no LLM and no API
key, so the interface and pipeline can be demonstrated and tested.

Its output must never be reported as LLM answer quality.
"""

from src.evaluation.evidence_checker import split_into_sentences
from src.evaluation.text_utils import content_tokens
from src.generation.answer_generator import NO_EVIDENCE_ANSWER
from src.generation.citations import analyze_citations, format_citation

OFFLINE_MODEL_NAME = "offline-extractive-preview"


class OfflineExtractiveGenerator:
    """Drop-in replacement for AnswerGenerator that never calls an API."""

    def __init__(self, max_sentences=3):
        self.model = OFFLINE_MODEL_NAME
        self.max_sentences = max_sentences

    def generate_answer(self, question, chunks):
        """Quote the best-matching sentence from each top passage."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string.")

        question_words = set(content_tokens(question))
        selected = []
        seen = set()

        for chunk in chunks[:self.max_sentences]:
            sentences = split_into_sentences(" ".join(chunk["text"].split()))

            if not sentences:
                continue

            # Pick the sentence sharing the most words with the question.
            best = max(
                sentences,
                key=lambda s: len(question_words & set(content_tokens(s))),
            )

            if best in seen:
                continue

            seen.add(best)
            citation = format_citation(
                chunk.get("source", "Unknown source"),
                chunk.get("page_numbers", []),
            )
            # Remove square brackets so quoted reference markers such as
            # "[12]" cannot be confused with our own citations.
            quote = best.replace("[", "(").replace("]", ")").rstrip(".!?")
            selected.append(f"{quote} {citation}.")

        answer = "\n\n".join(selected) or NO_EVIDENCE_ANSWER

        return {
            "question": question,
            "answer": answer,
            "model": self.model,
            "sources": [
                {
                    "chunk_id": chunk.get("chunk_id"),
                    "source": chunk.get("source", "Unknown source"),
                    "page_numbers": chunk.get("page_numbers", []),
                }
                for chunk in chunks
            ],
            **analyze_citations(answer, chunks),
        }
