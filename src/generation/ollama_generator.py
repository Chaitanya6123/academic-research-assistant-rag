"""
Local answer generation using Ollama.

Uses the same prompt, result structure, and citation analysis
as the existing OpenAI generator.
"""

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from src.generation.answer_generator import (
    AnswerGenerationError,
    NO_EVIDENCE_ANSWER,
)
from src.generation.citations import analyze_citations
from src.generation.prompts import SYSTEM_PROMPT, build_answer_prompt


class OllamaGenerator:
    """Generate evidence-grounded answers using a local Ollama model."""

    def __init__(
        self,
        model=None,
        host=None,
        timeout=180,
    ):
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
        self.host = (
            host or os.getenv("OLLAMA_HOST", "http://localhost:11434")
        ).rstrip("/")
        self.timeout = timeout

    def generate_answer(self, question, chunks):
        """Generate an answer using retrieved academic passages."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string.")

        if not isinstance(chunks, list):
            raise ValueError("Chunks must be provided as a list.")

        if not chunks:
            return self._build_result(question, NO_EVIDENCE_ANSWER, [])

        if any(
            not isinstance(chunk, dict)
            or not isinstance(chunk.get("text"), str)
            or not chunk["text"].strip()
            for chunk in chunks
        ):
            raise ValueError(
                "Every chunk must be a dictionary containing non-empty text."
            )

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": build_answer_prompt(question, chunks),
                },
            ],
            "stream": False,
            "options": {
                "temperature": 0,
                "num_predict": 256,
            },
        }

        request = Request(
            f"{self.host}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))

        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:300]
            raise AnswerGenerationError(
                f"Ollama returned HTTP {error.code}: {detail}"
            ) from error

        except (URLError, TimeoutError, OSError) as error:
            raise AnswerGenerationError(
                "Could not connect to Ollama. Make sure Ollama is running "
                "and the model is installed."
            ) from error

        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise AnswerGenerationError(
                "Ollama returned an invalid response."
            ) from error

        answer = result.get("message", {}).get("content")

        if not isinstance(answer, str) or not answer.strip():
            raise AnswerGenerationError(
                "Ollama returned an empty answer."
            )

        return self._build_result(question, answer.strip(), chunks)

    def _build_result(self, question, answer, chunks):
        """Return the same structure as the existing generators."""

        sources = [
            {
                "chunk_id": chunk.get("chunk_id"),
                "source": chunk.get("source", "Unknown source"),
                "page_numbers": chunk.get("page_numbers", []),
            }
            for chunk in chunks
        ]

        return {
            "question": question,
            "answer": answer,
            "model": self.model,
            "sources": sources,
            **analyze_citations(answer, chunks),
        }
