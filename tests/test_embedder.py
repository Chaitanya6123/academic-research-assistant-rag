
"""Tests for text embeddings and FAISS vector indexing."""

import numpy as np
import pytest

from src.retrieval.embedder import TextEmbedder
from src.retrieval.faiss_index import VectorIndex


def test_embedder_generates_embeddings():
    """Verify that the embedding model generates 384-dimensional vectors."""

    embedder = TextEmbedder()
    embeddings = embedder.generate_embeddings([
        "Academic research about retrieval systems.",
        "Machine learning and artificial intelligence."
    ])

    assert embeddings.shape == (2, 384)


def test_embedder_rejects_empty_input():
    """Verify that empty input raises an error."""

    embedder = TextEmbedder()

    with pytest.raises(ValueError):
        embedder.generate_embeddings([])


def test_embedder_rejects_blank_text():
    """Verify that blank text is rejected."""

    embedder = TextEmbedder()

    with pytest.raises(ValueError):
        embedder.generate_embeddings(["Valid text", " "])


def test_faiss_build_and_search():
    """Verify that FAISS returns the most similar chunk first."""

    chunks = [
        {"chunk_id": "1", "text": "machine learning research"},
        {"chunk_id": "2", "text": "cooking recipes"}
    ]

    embeddings = np.array([
        [1, 0, 0],
        [0, 1, 0]
    ], dtype=np.float32)

    index = VectorIndex()
    index.build(embeddings, chunks)

    results = index.search(
        np.array([1, 0, 0], dtype=np.float32),
        top_k=2
    )

    assert results[0]["chunk_id"] == "1"
    assert results[0]["similarity_score"] == pytest.approx(1.0)
    assert results[1]["chunk_id"] == "2"


def test_faiss_rejects_mismatched_metadata():
    """Verify that embeddings and chunks must have matching counts."""

    index = VectorIndex()

    with pytest.raises(ValueError):
        index.build(
            np.array([[1, 0]], dtype=np.float32),
            []
        )


def test_faiss_rejects_invalid_top_k():
    """Verify that invalid search limits are rejected."""

    index = VectorIndex()
    index.build(
        np.array([[1, 0]], dtype=np.float32),
        [{"chunk_id": "1", "text": "sample"}]
    )

    with pytest.raises(ValueError):
        index.search(np.array([1, 0]), top_k=0)


def test_faiss_save_and_load(tmp_path):
    """Verify that the FAISS index and metadata survive saving and loading."""

    chunks = [
        {"chunk_id": "1", "text": "research paper"}
    ]

    index = VectorIndex()
    index.build(
        np.array([[1, 0]], dtype=np.float32),
        chunks
    )

    index.save(tmp_path)
    loaded_index = VectorIndex.load(tmp_path)

    results = loaded_index.search(
        np.array([1, 0], dtype=np.float32)
    )

    assert results[0]["chunk_id"] == "1"
    assert results[0]["text"] == "research paper"


def test_faiss_rejects_search_before_build():
    """Verify that searching an uninitialized index raises an error."""

    index = VectorIndex()

    with pytest.raises(ValueError):
        index.search(np.array([1, 0], dtype=np.float32))
