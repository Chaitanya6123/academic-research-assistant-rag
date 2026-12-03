
"""Tests for LLM answer generation and source citations."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.generation.answer_generator import AnswerGenerator


@pytest.fixture
def sample_chunks():
    return [
        {
            "chunk_id": "1",
            "source": "rag_foundation.pdf",
            "page_numbers": [2, 3],
            "text": "Retrieval-Augmented Generation combines parametric and non-parametric memory."
        },
        {
            "chunk_id": "2",
            "source": "dense_passage_retrieval.pdf",
            "page_numbers": [4],
            "text": "Dense Passage Retrieval uses neural embeddings to retrieve relevant passages."
        }
    ]


@pytest.fixture
def mock_client():
    """Create a mock OpenAI client with a sample response."""

    client = Mock()

    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=(
                        "RAG combines parametric and non-parametric memory "
                        "[rag_foundation.pdf, p. 2]."
                    )
                )
            )
        ]
    )

    return client


def test_generate_answer_returns_structured_response(
    sample_chunks, mock_client
):
    generator = AnswerGenerator(
        model="test-model",
        client=mock_client
    )

    result = generator.generate_answer(
        "What is Retrieval-Augmented Generation?",
        sample_chunks
    )

    assert result["question"] == "What is Retrieval-Augmented Generation?"
    assert "parametric and non-parametric memory" in result["answer"]
    assert result["model"] == "test-model"
    assert len(result["sources"]) == 2


def test_generate_answer_sends_evidence_to_model(
    sample_chunks, mock_client
):
    generator = AnswerGenerator(client=mock_client)

    generator.generate_answer(
        "What is RAG?",
        sample_chunks
    )

    mock_client.chat.completions.create.assert_called_once()

    call_arguments = (
        mock_client.chat.completions.create.call_args.kwargs
    )

    prompt = call_arguments["messages"][1]["content"]

    assert "rag_foundation.pdf" in prompt
    assert "dense_passage_retrieval.pdf" in prompt
    assert "page(s) 2, 3" in prompt
    assert "Do not invent facts" in prompt


def test_generate_answer_handles_no_retrieved_chunks(mock_client):
    generator = AnswerGenerator(client=mock_client)

    result = generator.generate_answer(
        "What is RAG?",
        []
    )

    assert result["sources"] == []
    assert "could not find relevant academic evidence" in result["answer"]
    mock_client.chat.completions.create.assert_not_called()


def test_generate_answer_rejects_empty_question(mock_client):
    generator = AnswerGenerator(client=mock_client)

    with pytest.raises(ValueError):
        generator.generate_answer("  ", [])


def test_generate_answer_rejects_invalid_chunks(mock_client):
    generator = AnswerGenerator(client=mock_client)

    with pytest.raises(ValueError):
        generator.generate_answer(
            "What is RAG?",
            [{"source": "paper.pdf", "text": ""}]
        )


def test_generate_answer_rejects_non_list_chunks(mock_client):
    generator = AnswerGenerator(client=mock_client)

    with pytest.raises(ValueError):
        generator.generate_answer(
            "What is RAG?",
            "not a list"
        )


def test_generator_requires_api_key_without_injected_client(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValueError):
        AnswerGenerator()


def test_generator_uses_environment_model(monkeypatch, mock_client):
    monkeypatch.setenv("LLM_MODEL", "custom-test-model")

    generator = AnswerGenerator(client=mock_client)

    assert generator.model == "custom-test-model"
