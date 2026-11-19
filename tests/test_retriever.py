
"""Tests for keyword, semantic, and hybrid retrieval."""

import numpy as np
import pytest

from src.retrieval.retriever import Retriever


@pytest.fixture
def sample_chunks():
    return [
        {
            "chunk_id": "1",
            "source": "paper_a.pdf",
            "page_numbers": [1],
            "text": "Retrieval augmented generation combines retrieval with language models."
        },
        {
            "chunk_id": "2",
            "source": "paper_b.pdf",
            "page_numbers": [3],
            "text": "Machine learning models can classify images and recognize patterns."
        },
        {
            "chunk_id": "3",
            "source": "paper_c.pdf",
            "page_numbers": [5],
            "text": "Dense passage retrieval uses embeddings to find relevant documents."
        }
    ]


class FakeEmbedder:
    """Provide predictable embeddings without loading a real model."""

    def generate_embeddings(self, texts):
        return np.array([[1.0, 0.0, 0.0]], dtype=np.float32)


class FakeVectorIndex:
    """Provide predictable semantic search results."""

    def search(self, query_embedding, top_k=5):
        chunks = [
            {
                "chunk_id": "3",
                "source": "paper_c.pdf",
                "page_numbers": [5],
                "text": "Dense passage retrieval uses embeddings to find relevant documents.",
                "similarity_score": 0.95
            },
            {
                "chunk_id": "1",
                "source": "paper_a.pdf",
                "page_numbers": [1],
                "text": "Retrieval augmented generation combines retrieval with language models.",
                "similarity_score": 0.80
            }
        ]

        return chunks[:top_k]


def test_keyword_search_returns_relevant_chunks(sample_chunks):
    retriever = Retriever(sample_chunks)

    results = retriever.keyword_search("retrieval generation", top_k=2)

    assert len(results) == 2
    assert results[0]["chunk_id"] == "1"
    assert results[0]["retrieval_method"] == "keyword"


def test_keyword_search_preserves_metadata(sample_chunks):
    retriever = Retriever(sample_chunks)

    results = retriever.keyword_search("machine learning", top_k=1)

    assert results[0]["source"] == "paper_b.pdf"
    assert results[0]["page_numbers"] == [3]


def test_keyword_search_returns_empty_for_no_match(sample_chunks):
    retriever = Retriever(sample_chunks)

    results = retriever.keyword_search("quantum physics", top_k=5)

    assert results == []


def test_semantic_search_returns_results(sample_chunks):
    retriever = Retriever(
        sample_chunks,
        embedder=FakeEmbedder(),
        vector_index=FakeVectorIndex()
    )

    results = retriever.semantic_search("retrieval methods", top_k=2)

    assert len(results) == 2
    assert results[0]["chunk_id"] == "3"
    assert results[0]["retrieval_method"] == "semantic"


def test_hybrid_search_combines_rankings(sample_chunks):
    retriever = Retriever(
        sample_chunks,
        embedder=FakeEmbedder(),
        vector_index=FakeVectorIndex()
    )

    results = retriever.hybrid_search("retrieval generation", top_k=3)

    result_ids = [result["chunk_id"] for result in results]

    assert len(results) == 2
    assert result_ids == ["1", "3"]
    assert all(result["retrieval_method"] == "hybrid" for result in results)


def test_hybrid_search_combines_shared_chunk_scores(sample_chunks):
    retriever = Retriever(
        sample_chunks,
        embedder=FakeEmbedder(),
        vector_index=FakeVectorIndex()
    )

    results = retriever.hybrid_search("retrieval generation", top_k=3)
    shared_chunk = next(result for result in results if result["chunk_id"] == "1")

    assert shared_chunk["hybrid_score"] > 1 / 61


def test_retrieval_rejects_empty_query(sample_chunks):
    retriever = Retriever(sample_chunks)

    with pytest.raises(ValueError):
        retriever.keyword_search("  ")


def test_retrieval_rejects_invalid_top_k(sample_chunks):
    retriever = Retriever(sample_chunks)

    with pytest.raises(ValueError):
        retriever.keyword_search("retrieval", top_k=0)


def test_semantic_search_requires_dependencies(sample_chunks):
    retriever = Retriever(sample_chunks)

    with pytest.raises(ValueError):
        retriever.semantic_search("retrieval")


def test_hybrid_search_rejects_invalid_rrf_constant(sample_chunks):
    retriever = Retriever(
        sample_chunks,
        embedder=FakeEmbedder(),
        vector_index=FakeVectorIndex()
    )

    with pytest.raises(ValueError):
        retriever.hybrid_search("retrieval", rrf_k=0)
