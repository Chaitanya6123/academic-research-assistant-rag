
"""
Retrieval module.

Provides keyword, semantic, and hybrid retrieval strategies
for finding relevant passages in academic research papers.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class Retriever:
    """Retrieve relevant academic text chunks using different strategies."""

    def __init__(self, chunks, embedder=None, vector_index=None):
        self.chunks = chunks
        self.embedder = embedder
        self.vector_index = vector_index

        # Store the text from each chunk for keyword retrieval.
        self.texts = [
            chunk.get("text", "")
            for chunk in chunks
        ]

        # Prepare the TF-IDF model when usable text is available.
        self.vectorizer = None
        self.tfidf_matrix = None

        valid_texts = [
            text if isinstance(text, str) else ""
            for text in self.texts
        ]

        if any(text.strip() for text in valid_texts):
            self.vectorizer = TfidfVectorizer(
                stop_words="english"
            )
            self.tfidf_matrix = self.vectorizer.fit_transform(
                valid_texts
            )

    def keyword_search(self, query, top_k=5):
        """Retrieve chunks using TF-IDF keyword similarity."""

        self._validate_query(query, top_k)

        if self.vectorizer is None:
            return []

        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(
            query_vector,
            self.tfidf_matrix
        ).flatten()

        ranked_indices = np.argsort(scores)[::-1][:top_k]

        results = []

        for index in ranked_indices:
            if scores[index] <= 0:
                continue

            result = self.chunks[index].copy()
            result["retrieval_score"] = float(scores[index])
            result["retrieval_method"] = "keyword"
            results.append(result)

        return results

    def semantic_search(self, query, top_k=5):
        """Retrieve chunks using embeddings and a FAISS vector index."""

        self._validate_query(query, top_k)

        if self.embedder is None or self.vector_index is None:
            raise ValueError(
                "Semantic retrieval requires an embedder and vector index."
            )

        query_embedding = self.embedder.generate_embeddings([query])[0]

        results = self.vector_index.search(
            query_embedding,
            top_k=top_k
        )

        for result in results:
            result["retrieval_method"] = "semantic"

        return results

    def hybrid_search(self, query, top_k=5, rrf_k=60):
        """
        Combine keyword and semantic rankings using
        Reciprocal Rank Fusion (RRF).
        """

        self._validate_query(query, top_k)

        if rrf_k <= 0:
            raise ValueError("RRF constant must be greater than zero.")

        keyword_results = self.keyword_search(query, top_k)
        semantic_results = self.semantic_search(query, top_k)

        combined = {}

        # Add keyword ranking contributions.
        for rank, result in enumerate(keyword_results, start=1):
            chunk_id = result["chunk_id"]

            combined[chunk_id] = {
                **result,
                "hybrid_score": 1 / (rrf_k + rank)
            }

        # Add semantic ranking contributions.
        for rank, result in enumerate(semantic_results, start=1):
            chunk_id = result["chunk_id"]
            contribution = 1 / (rrf_k + rank)

            if chunk_id in combined:
                combined[chunk_id]["hybrid_score"] += contribution
            else:
                combined[chunk_id] = {
                    **result,
                    "hybrid_score": contribution
                }

        ranked_results = sorted(
            combined.values(),
            key=lambda item: item["hybrid_score"],
            reverse=True
        )

        for result in ranked_results:
            result["retrieval_method"] = "hybrid"

        return ranked_results[:top_k]

    @staticmethod
    def _validate_query(query, top_k):
        """Validate query text and result count."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
