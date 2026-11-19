
"""
FAISS vector index module.

Stores text embeddings and retrieves the most similar
academic text chunks using cosine similarity.
"""

import json
from pathlib import Path

import faiss
import numpy as np


class VectorIndex:
    """Build, search, save, and load a FAISS vector index."""

    def __init__(self):
        self.index = None
        self.chunks = []

    def build(self, embeddings, chunks):
        """Build a searchable index from embeddings and chunk metadata."""

        embeddings = np.asarray(embeddings, dtype=np.float32)

        if embeddings.ndim != 2 or embeddings.shape[0] == 0:
            raise ValueError("Embeddings must be a non-empty 2D array.")

        if len(chunks) != embeddings.shape[0]:
            raise ValueError("Each embedding must have matching chunk metadata.")

        if not np.isfinite(embeddings).all():
            raise ValueError("Embeddings must contain only finite values.")

        # Normalize vectors so inner product represents cosine similarity.
        normalized_embeddings = embeddings.copy()
        faiss.normalize_L2(normalized_embeddings)

        # IndexFlatIP performs exact inner-product similarity search.
        self.index = faiss.IndexFlatIP(normalized_embeddings.shape[1])
        self.index.add(normalized_embeddings)

        # Keep metadata in the same order as the indexed vectors.
        self.chunks = chunks

    def search(self, query_embedding, top_k=5):
        """Return the most similar chunks for a query embedding."""

        if self.index is None:
            raise ValueError("Build or load an index before searching.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        ).reshape(1, -1)

        if query_embedding.shape[1] != self.index.d:
            raise ValueError("Query embedding dimension does not match the index.")

        if not np.isfinite(query_embedding).all():
            raise ValueError("Query embedding must contain only finite values.")

        faiss.normalize_L2(query_embedding)

        scores, indices = self.index.search(
            query_embedding,
            min(top_k, self.index.ntotal)
        )

        results = []

        for score, index_position in zip(scores[0], indices[0]):
            if index_position == -1:
                continue

            result = self.chunks[index_position].copy()
            result["similarity_score"] = float(score)
            results.append(result)

        return results

    def save(self, output_directory):
        """Save the FAISS index and its chunk metadata."""

        if self.index is None:
            raise ValueError("There is no index to save.")

        output_directory = Path(output_directory)
        output_directory.mkdir(parents=True, exist_ok=True)

        faiss.write_index(
            self.index,
            str(output_directory / "papers.index")
        )

        with (output_directory / "chunks.json").open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(self.chunks, file, indent=4, ensure_ascii=False)

    @classmethod
    def load(cls, input_directory):
        """Load a previously saved FAISS index and its metadata."""

        input_directory = Path(input_directory)
        index_path = input_directory / "papers.index"
        metadata_path = input_directory / "chunks.json"

        if not index_path.exists() or not metadata_path.exists():
            raise FileNotFoundError("Index or metadata file is missing.")

        vector_index = cls()
        vector_index.index = faiss.read_index(str(index_path))

        with metadata_path.open("r", encoding="utf-8") as file:
            vector_index.chunks = json.load(file)

        if vector_index.index.ntotal != len(vector_index.chunks):
            raise ValueError("Index and metadata counts do not match.")

        return vector_index
