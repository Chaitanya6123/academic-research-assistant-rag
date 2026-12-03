"""Tests for local Ollama answer generation."""

import json
from unittest.mock import Mock

import pytest

from src.generation.answer_generator import AnswerGenerationError
from src.generation.ollama_generator import OllamaGenerator


@pytest.fixture
def sample_chunks():
    return [
        {
            "chunk_id": "1",
            "source": "rag_foundation.pdf",
            "page_numbers": [2, 3],
            "text": (
                "Retrieval-Augmented Generation combines "
                "parametric and non-parametric memory."
            ),
        }
    ]


def test_ollama_generates_structured_answer(monkeypatch, sample_chunks):
    response_data = {
        "message": {
            "content": (
                "RAG combines parametric and non-parametric memory "
                "[rag_foundation.pdf, p. 2]."
            )
        }
    }

    mock_response = Mock()
    mock_response.__enter__ = Mock(return_value=mock_response)
    mock_response.__exit__ = Mock(return_value=False)
    mock_response.read.return_value = json.dumps(response_data).encode()

    from unittest.mock import patch

    with patch(
        "src.generation.ollama_generator.urlopen",
        return_value=mock_response,
    ):
        generator = OllamaGenerator()
        result = generator.generate_answer("What is RAG?", sample_chunks)

    assert result["question"] == "What is RAG?"
    assert "parametric and non-parametric memory" in result["answer"]
    assert result["model"] == "qwen2.5:3b"
    assert len(result["sources"]) == 1


def test_ollama_sends_question_and_evidence(sample_chunks):
    response_data = {"message": {"content": "RAG combines two types of memory."}}
    mock_response = Mock()
    mock_response.__enter__ = Mock(return_value=mock_response)
    mock_response.__exit__ = Mock(return_value=False)
    mock_response.read.return_value = json.dumps(response_data).encode()

    from unittest.mock import patch

    with patch(
        "src.generation.ollama_generator.urlopen",
        return_value=mock_response,
    ) as mock_urlopen:
        OllamaGenerator().generate_answer("What is RAG?", sample_chunks)

    request = mock_urlopen.call_args.args[0]
    payload = json.loads(request.data.decode())

    assert request.full_url == "http://localhost:11434/api/chat"
    assert payload["model"] == "qwen2.5:3b"
    assert payload["stream"] is False
    assert "rag_foundation.pdf" in payload["messages"][1]["content"]


def test_ollama_handles_no_evidence(sample_chunks):
    result = OllamaGenerator().generate_answer("What is RAG?", [])

    assert result["sources"] == []
    assert "could not find relevant academic evidence" in result["answer"]


def test_ollama_rejects_empty_question():
    with pytest.raises(ValueError):
        OllamaGenerator().generate_answer(" ", [])


def test_ollama_rejects_invalid_chunks():
    with pytest.raises(ValueError):
        OllamaGenerator().generate_answer(
            "What is RAG?",
            [{"text": ""}],
        )


def test_ollama_rejects_non_list_chunks():
    with pytest.raises(ValueError):
        OllamaGenerator().generate_answer("What is RAG?", "invalid")


def test_ollama_handles_connection_error(sample_chunks):
    from unittest.mock import patch
    from urllib.error import URLError

    with patch(
        "src.generation.ollama_generator.urlopen",
        side_effect=URLError("connection refused"),
    ):
        with pytest.raises(AnswerGenerationError, match="Could not connect"):
            OllamaGenerator().generate_answer("What is RAG?", sample_chunks)


def test_ollama_uses_environment_configuration(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "custom-model")
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434/")

    generator = OllamaGenerator()

    assert generator.model == "custom-model"
    assert generator.host == "http://127.0.0.1:11434"
