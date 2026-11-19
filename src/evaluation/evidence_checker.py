
"""
Sentence-level evidence checking.

Compares individual answer sentences against retrieved evidence
passages using TF-IDF cosine similarity.
"""

import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class EvidenceChecker:
    """Check whether answer sentences have matching evidence."""

    def __init__(self, threshold=0.15):
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1.")

        self.threshold = threshold

    def split_sentences(self, answer):
        """Split an answer into individual sentences."""

        if not isinstance(answer, str):
            raise TypeError("Answer must be a string.")

        answer = answer.strip()

        if not answer:
            return []

        sentences = re.split(r"(?<=[.!?])\s+", answer)

        return [sentence.strip() for sentence in sentences if sentence.strip()]

    def check_sentence(self, sentence, evidence_passages):
        """Compare one sentence against available evidence passages."""

        if not evidence_passages:
            return {
                "sentence": sentence,
                "status": "unsupported",
                "similarity_score": 0.0,
                "supporting_evidence": None
            }

        if any(
            not isinstance(passage, str) or not passage.strip()
            for passage in evidence_passages
        ):
            raise ValueError("Evidence passages must be non-empty strings.")

        documents = [sentence] + evidence_passages

        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(documents)

        scores = cosine_similarity(
            tfidf_matrix[0:1],
            tfidf_matrix[1:]
        )[0]

        best_index = scores.argmax()
        best_score = float(scores[best_index])

        return {
            "sentence": sentence,
            "status": (
                "supported"
                if best_score >= self.threshold
                else "unsupported"
            ),
            "similarity_score": best_score,
            "supporting_evidence": (
                evidence_passages[best_index]
                if best_score >= self.threshold
                else None
            )
        }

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

        sentences = self.split_sentences(answer)

        results = [
            self.check_sentence(sentence, evidence_passages)
            for sentence in sentences
        ]

        return {
            "answer": answer,
            "sentence_results": results,
            "total_sentences": len(results),
            "supported_count": sum(
                result["status"] == "supported"
                for result in results
            ),
            "unsupported_count": sum(
                result["status"] == "unsupported"
                for result in results
            )
        }
