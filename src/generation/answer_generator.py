
"""
Answer generation module.

Uses an OpenAI language model to answer research questions
based on retrieved academic passages, with source citations.
"""

import os

from openai import OpenAI


class AnswerGenerator:
    """Generate evidence-grounded answers using an OpenAI model."""

    def __init__(self, model=None, client=None):
        """
        Initialize the answer generator.

        The API key is loaded from the OPENAI_API_KEY environment
        variable. A client can be injected for automated testing.
        """

        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")

        api_key = os.getenv("OPENAI_API_KEY")

        if client is not None:
            self.client = client
        elif api_key:
            self.client = OpenAI(api_key=api_key)
        else:
            raise ValueError(
                "OPENAI_API_KEY is not configured."
            )

    @staticmethod
    def _build_prompt(question, chunks):
        """Construct a prompt using the question and retrieved evidence."""

        evidence_sections = []

        for index, chunk in enumerate(chunks, start=1):
            source = chunk.get("source", "Unknown source")
            pages = chunk.get("page_numbers", [])
            text = chunk.get("text", "")

            page_reference = ", ".join(str(page) for page in pages)
            if not page_reference:
                page_reference = "Unknown page"

            evidence_sections.append(
                f"[Source {index}: {source}, page(s) {page_reference}]\n"
                f"{text}"
            )

        evidence = "\n\n".join(evidence_sections)

        return f"""
Answer the research question using only the academic evidence
provided below.

Rules:
1. Use only information supported by the supplied passages.
2. Do not invent facts, sources, page numbers, or citations.
3. Cite supporting claims using this format:
   [filename, p. X]
4. If multiple pages support a claim, include all relevant pages.
5. If the evidence is insufficient, clearly say so.
6. Do not use outside knowledge to fill gaps.
7. Write a clear and direct answer.

Research question:
{question}

Retrieved academic evidence:
{evidence}

Provide an evidence-grounded answer with citations.
"""

    def generate_answer(self, question, chunks):
        """
        Generate an answer from retrieved academic passages.

        Returns a dictionary containing the question, answer,
        model name, and source metadata.
        """

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string.")

        if not isinstance(chunks, list):
            raise ValueError("Chunks must be provided as a list.")

        if not chunks:
            return {
                "question": question,
                "answer": (
                    "I could not find relevant academic evidence "
                    "to answer this question."
                ),
                "model": self.model,
                "sources": []
            }

        if any(
            not isinstance(chunk, dict)
            or not isinstance(chunk.get("text"), str)
            or not chunk["text"].strip()
            for chunk in chunks
        ):
            raise ValueError(
                "Every chunk must be a dictionary containing non-empty text."
            )

        prompt = self._build_prompt(question, chunks)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an academic research assistant. "
                        "Provide accurate answers grounded only in "
                        "the supplied academic evidence."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0
        )

        answer = response.choices[0].message.content

        sources = [
            {
                "source": chunk.get("source", "Unknown source"),
                "page_numbers": chunk.get("page_numbers", [])
            }
            for chunk in chunks
        ]

        return {
            "question": question,
            "answer": answer,
            "model": self.model,
            "sources": sources
        }
