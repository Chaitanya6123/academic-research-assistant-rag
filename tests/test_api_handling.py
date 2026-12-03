"""Tests for prompt content, API error handling, and the offline preview."""

from types import SimpleNamespace
from unittest.mock import Mock

import openai
import pytest

from src.generation.answer_generator import (
    AnswerGenerationError,
    AnswerGenerator,
)
from src.generation.offline_generator import OfflineExtractiveGenerator
from src.generation.prompts import INSUFFICIENT_EVIDENCE_PHRASE

CHUNKS = [{
    "chunk_id": "1",
    "source": "paper.pdf",
    "page_numbers": [1],
    "text": "Dense retrieval encodes passages as vectors [12]. Other text.",
}]


def reply(content):
    """Imitate the shape of a Chat Completions response."""

    message = SimpleNamespace(content=content)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def api_error(error_class, text):
    """Create an SDK error without depending on its HTTP library."""

    # Skip the SDK constructor, which expects a real HTTP response.
    error = error_class.__new__(error_class)
    Exception.__init__(error, text)
    return error


def test_prompt_includes_abstention_phrase():
    prompt = AnswerGenerator._build_prompt("Q?", CHUNKS)

    assert INSUFFICIENT_EVIDENCE_PHRASE in prompt
    assert "[filename.pdf, p. X]" in prompt


def test_result_includes_citation_analysis():
    client = Mock()
    client.chat.completions.create.return_value = reply(
        "Passages become vectors [paper.pdf, p. 1]."
    )

    result = AnswerGenerator(client=client).generate_answer("How?", CHUNKS)

    assert result["formatted_answer"] == "Passages become vectors [1]."
    assert result["sources"][0]["chunk_id"] == "1"


def test_retries_without_temperature_when_rejected():
    client = Mock()
    client.chat.completions.create.side_effect = [
        api_error(openai.BadRequestError, "temperature unsupported"),
        reply("Answer [paper.pdf, p. 1]."),
    ]

    AnswerGenerator(client=client).generate_answer("How?", CHUNKS)

    last_call = client.chat.completions.create.call_args.kwargs
    assert "temperature" not in last_call


def test_api_errors_become_readable_messages():
    client = Mock()
    client.chat.completions.create.side_effect = api_error(
        openai.AuthenticationError, "bad key"
    )

    with pytest.raises(AnswerGenerationError, match="API key was rejected"):
        AnswerGenerator(client=client).generate_answer("How?", CHUNKS)


@pytest.mark.parametrize("content", [None, "", "   "])
def test_empty_model_reply_is_an_error(content):
    client = Mock()
    client.chat.completions.create.return_value = reply(content)

    with pytest.raises(AnswerGenerationError):
        AnswerGenerator(client=client).generate_answer("How?", CHUNKS)


def test_placeholder_key_is_rejected(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "your_api_key_here")

    with pytest.raises(ValueError):
        AnswerGenerator()


def test_offline_preview_cites_retrieved_pages():
    result = OfflineExtractiveGenerator().generate_answer(
        "What does dense retrieval encode?", CHUNKS
    )

    assert result["invalid_count"] == 0
    assert result["references"][0]["source"] == "paper.pdf"
    assert "(12)" in result["answer"]


def test_offline_preview_without_evidence():
    result = OfflineExtractiveGenerator().generate_answer("Anything?", [])

    assert "could not find" in result["answer"]
