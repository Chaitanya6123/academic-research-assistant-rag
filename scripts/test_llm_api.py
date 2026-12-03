"""
Check that the LLM API is configured and responding.

Usage (from the repository root):
    python -m scripts.test_llm_api

Sends one small request, which may incur a very small API charge.
Exit codes: 0 success, 1 configuration problem, 2 API failure.
"""

import sys

from src.config import load_settings
from src.generation.answer_generator import (
    AnswerGenerationError,
    AnswerGenerator,
)

# Made-up evidence: tests the connection and citation format only.
SAMPLE_CHUNKS = [{
    "chunk_id": "sample",
    "source": "api_test_sample.pdf",
    "page_numbers": [1],
    "text": "The fictional Zeta system stores its documents in a blue index.",
}]

SAMPLE_QUESTION = "Where does the Zeta system store its documents?"


def main():
    """Run the connectivity check and print a short report."""

    try:
        settings = load_settings()
        generator = AnswerGenerator(model=settings.llm_model)
    except ValueError as error:
        print(f"Configuration error: {error}")
        print("Copy .env.example to .env and add your API key.")
        return 1

    print(f"Contacting model: {generator.model}")

    try:
        result = generator.generate_answer(SAMPLE_QUESTION, SAMPLE_CHUNKS)
    except AnswerGenerationError as error:
        print(f"API test FAILED: {error}")
        return 2

    verified = [c for c in result["citations"] if c["status"] == "verified"]

    print(f"Answer: {result['answer']}")
    print("API connection: OK")
    print(f"Citation format: {'OK' if verified else 'WARNING - not followed'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
