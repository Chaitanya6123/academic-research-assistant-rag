"""
Answer generation module.

Uses an OpenAI language model to answer research questions
based on retrieved academic passages, with source citations.
"""

import os

import openai
from openai import OpenAI

from src.generation.citations import analyze_citations
from src.generation.prompts import SYSTEM_PROMPT, build_answer_prompt

# Value shipped in .env.example; it is not a usable key.
PLACEHOLDER_API_KEY = "your_api_key_here"

NO_EVIDENCE_ANSWER = (
    "I could not find relevant academic evidence "
    "to answer this question."
)


class AnswerGenerationError(RuntimeError):
    """Raised when the language model cannot return a usable answer."""


def describe_api_error(error):
    """Translate an OpenAI SDK error into an actionable message."""

    # Order matters: the timeout class is a subclass of the connection class.
    messages = (
        (openai.AuthenticationError,
         "The API key was rejected. Check OPENAI_API_KEY."),
        (openai.PermissionDeniedError,
         "This API key is not permitted to use the requested model."),
        (openai.NotFoundError,
         "The model or endpoint was not found. Check LLM_MODEL."),
        (openai.RateLimitError,
         "Rate limit or quota reached. Check billing, then retry."),
        (openai.APITimeoutError,
         "The request timed out. Please retry."),
        (openai.APIConnectionError,
         "Could not connect to the API. Check your network connection."),
    )

    for error_type, message in messages:
        if isinstance(error, error_type):
            return message

    return f"The language model request failed ({type(error).__name__})."


class AnswerGenerator:
    """Generate evidence-grounded answers using an OpenAI model."""

    def __init__(self, model=None, client=None, timeout=60.0):
        """
        Initialize the answer generator.

        The API key is loaded from the OPENAI_API_KEY environment
        variable. A client can be injected for automated testing.
        """

        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")

        api_key = (os.getenv("OPENAI_API_KEY") or "").strip()

        if client is not None:
            self.client = client
        elif api_key and api_key != PLACEHOLDER_API_KEY:
            self.client = OpenAI(
                api_key=api_key,
                timeout=timeout,
                max_retries=2
            )
        else:
            raise ValueError(
                "OPENAI_API_KEY is not configured."
            )

    @staticmethod
    def _build_prompt(question, chunks):
        """Construct a prompt using the question and retrieved evidence."""

        return build_answer_prompt(question, chunks)

    def _request_completion(self, messages):
        """
        Call the Chat Completions API.

        Temperature 0 is preferred for repeatable answers. Some newer
        models reject that setting, so retry once without it.
        """

        try:
            return self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0
            )
        except openai.BadRequestError as error:
            if "temperature" not in str(error).lower():
                raise

            return self.client.chat.completions.create(
                model=self.model,
                messages=messages
            )

    def generate_answer(self, question, chunks):
        """
        Generate an answer from retrieved academic passages.

        Returns a dictionary containing the question, answer, model name,
        retrieved source metadata, and verified citation details.
        """

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string.")

        if not isinstance(chunks, list):
            raise ValueError("Chunks must be provided as a list.")

        # With no evidence, answer locally and avoid a paid API call.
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

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": self._build_prompt(question, chunks)}
        ]

        try:
            response = self._request_completion(messages)
        except openai.OpenAIError as error:
            raise AnswerGenerationError(describe_api_error(error)) from error

        choices = getattr(response, "choices", None)
        answer = choices[0].message.content if choices else None

        if not isinstance(answer, str) or not answer.strip():
            raise AnswerGenerationError(
                "The language model returned an empty answer."
            )

        return self._build_result(question, answer.strip(), chunks)

    def _build_result(self, question, answer, chunks):
        """Assemble the structured response, including citation checks."""

        sources = [
            {
                "chunk_id": chunk.get("chunk_id"),
                "source": chunk.get("source", "Unknown source"),
                "page_numbers": chunk.get("page_numbers", [])
            }
            for chunk in chunks
        ]

        return {
            "question": question,
            "answer": answer,
            "model": self.model,
            "sources": sources,
            **analyze_citations(answer, chunks)
        }
