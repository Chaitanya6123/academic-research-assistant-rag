"""End-to-end tests using temporary PDFs and no network access."""

import numpy as np
import pymupdf
import pytest

from src.generation.offline_generator import OfflineExtractiveGenerator
from src.generation.prompts import INSUFFICIENT_EVIDENCE_PHRASE
from src.pipeline import PipelineError, RAGPipeline, is_abstention
from src.retrieval.faiss_index import VectorIndex

QUESTION = "Which baseline is robust for retrieval?"


@pytest.fixture
def paper_folder(tmp_path):
    """Create two small PDFs."""

    papers = {
        "beir.pdf": "BM25 is a robust baseline for retrieval.",
        "vision.pdf": "Convolutional networks classify natural images.",
    }

    for name, text in papers.items():
        with pymupdf.open() as document:
            document.new_page().insert_text((72, 72), text)
            document.save(tmp_path / name)

    return tmp_path


class FakeEmbedder:
    """Two-dimensional stand-in: [mentions retrieval, does not]."""

    def generate_embeddings(self, texts):
        return np.array(
            [[1.0, 0.1] if "retrieval" in t else [0.1, 1.0] for t in texts],
            dtype=np.float32,
        )


def fake_builder(chunks, model_name):
    embedder = FakeEmbedder()
    index = VectorIndex()
    index.build(
        embedder.generate_embeddings([c["text"] for c in chunks]), chunks
    )
    return embedder, index


def failing_builder(chunks, model_name):
    raise OSError("model download blocked")


@pytest.mark.parametrize("method", ["keyword", "semantic", "hybrid"])
@pytest.mark.parametrize("strategy", ["fixed_size", "section_based"])
def test_full_pipeline(paper_folder, method, strategy):
    pipeline = RAGPipeline.from_pdf_directory(
        paper_folder, strategy=strategy, semantic_builder=fake_builder
    )

    result = pipeline.ask(
        QUESTION, OfflineExtractiveGenerator(), method, top_k=1
    )

    assert result["references"][0]["source"] == "beir.pdf"
    assert result["references"][0]["page_numbers"] == [1]
    assert result["evidence_check"]["supported_count"] == 1


def test_embedding_failure_falls_back_to_keyword(paper_folder):
    pipeline = RAGPipeline.from_pdf_directory(
        paper_folder, semantic_builder=failing_builder
    )

    assert pipeline.available_methods == ("keyword",)
    assert "model download blocked" in pipeline.semantic_error

    with pytest.raises(PipelineError):
        pipeline.retrieve(QUESTION, "hybrid")


def test_no_matches_returns_abstention(paper_folder):
    pipeline = RAGPipeline.from_pdf_directory(
        paper_folder, use_semantic=False
    )

    result = pipeline.ask(
        "zzzz qqqq", OfflineExtractiveGenerator(), "keyword"
    )

    assert result["abstained"]
    assert result["evidence_check"] is None


def test_partial_answer_is_not_an_abstention():
    assert is_abstention(INSUFFICIENT_EVIDENCE_PHRASE)
    assert not is_abstention(
        "BM25 is robust. " + INSUFFICIENT_EVIDENCE_PHRASE
    )


def test_empty_folder_is_reported(tmp_path):
    with pytest.raises(PipelineError, match="No PDF files"):
        RAGPipeline.from_pdf_directory(tmp_path)


def test_unreadable_pdf_is_listed(paper_folder):
    (paper_folder / "broken.pdf").write_bytes(b"not a pdf")

    pipeline = RAGPipeline.from_pdf_directory(
        paper_folder, use_semantic=False
    )

    assert pipeline.skipped_files == ["broken.pdf"]
