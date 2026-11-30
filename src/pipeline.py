"""
End-to-end RAG pipeline.

Connects the project's components without changing them:

    PDFs -> extraction -> chunking -> retrieval -> LLM answer
         -> citation verification -> sentence-level evidence check
"""

import copy
import time
from pathlib import Path

from src.evaluation.evidence_checker import EvidenceChecker
from src.generation.answer_generator import NO_EVIDENCE_ANSWER
from src.generation.prompts import INSUFFICIENT_EVIDENCE_PHRASE
from src.preprocessing.pdf_extractor import extract_directory
from src.preprocessing.text_chunker import (
    fixed_size_chunking,
    section_based_chunking,
)
from src.retrieval.retriever import Retriever

RETRIEVAL_METHODS = ("hybrid", "keyword", "semantic")

CHUNKING_STRATEGIES = {
    "fixed_size": fixed_size_chunking,
    "section_based": section_based_chunking,
}


class PipelineError(RuntimeError):
    """Raised when the pipeline cannot be built or queried."""


def is_abstention(answer):
    """True when the answer says the evidence is not sufficient."""

    normalized = " ".join(answer.lower().split())
    phrases = (INSUFFICIENT_EVIDENCE_PHRASE, NO_EVIDENCE_ANSWER)

    # Only a whole-answer refusal counts; partial answers are still checked.
    return any(normalized == phrase.lower() for phrase in phrases)


def build_semantic_components(chunks, model_name):
    """Load the embedding model and index every chunk with FAISS."""

    # Imported here so keyword-only use does not load heavy libraries.
    from src.retrieval.embedder import TextEmbedder
    from src.retrieval.faiss_index import VectorIndex

    embedder = TextEmbedder(model_name)
    index = VectorIndex()
    index.build(
        embedder.generate_embeddings([chunk["text"] for chunk in chunks]),
        chunks,
    )

    return embedder, index


class RAGPipeline:
    """Answer questions over a prepared collection of text chunks."""

    def __init__(self, chunks, embedder=None, vector_index=None,
                 checker=None, semantic_error=None, skipped_files=None):
        # Blank chunks cannot be used as evidence.
        self.chunks = [c for c in chunks if c.get("text", "").strip()]

        if not self.chunks:
            raise PipelineError(
                "No readable text was found. Add text-based PDFs "
                "(scanned images need OCR first)."
            )

        self.retriever = Retriever(self.chunks, embedder, vector_index)
        self.checker = checker or EvidenceChecker()
        self.semantic_available = (
            embedder is not None and vector_index is not None
        )
        self.semantic_error = semantic_error
        self.skipped_files = skipped_files or []

    @classmethod
    def from_pdf_directory(cls, directory, strategy="fixed_size",
                           embedding_model=None, use_semantic=True,
                           checker=None,
                           semantic_builder=build_semantic_components):
        """
        Extract, chunk, and index every PDF in a directory.

        If the embedding model cannot be loaded, the pipeline still works
        with keyword retrieval and records the reason in semantic_error.
        """

        if strategy not in CHUNKING_STRATEGIES:
            raise PipelineError(f"Unknown chunking strategy: {strategy}")

        directory = Path(directory)

        if not directory.is_dir():
            raise PipelineError(f"Paper folder not found: {directory}")

        pdf_names = sorted(path.name for path in directory.glob("*.pdf"))

        if not pdf_names:
            raise PipelineError(f"No PDF files found in: {directory}")

        documents = extract_directory(directory)
        readable = {
            doc["filename"]
            for doc in documents
            if any(page["text"] for page in doc["pages"])
        }
        chunks = CHUNKING_STRATEGIES[strategy](documents)

        embedder = index = error_message = None

        if use_semantic and chunks:
            model = embedding_model or (
                "sentence-transformers/all-MiniLM-L6-v2"
            )

            try:
                embedder, index = semantic_builder(chunks, model)
            except Exception as error:  # network, disk, or library failure
                error_message = f"{type(error).__name__}: {error}"

        return cls(
            chunks,
            embedder=embedder,
            vector_index=index,
            checker=checker,
            semantic_error=error_message,
            skipped_files=[n for n in pdf_names if n not in readable],
        )

    def with_checker(self, checker):
        """Copy that shares the indexes but uses a different checker."""

        clone = copy.copy(self)
        clone.checker = checker
        return clone

    @property
    def sources(self):
        """Names of the papers that contributed searchable text."""

        return sorted({c.get("source", "Unknown source") for c in self.chunks})

    @property
    def available_methods(self):
        """Retrieval methods that can run with the loaded components."""

        return RETRIEVAL_METHODS if self.semantic_available else ("keyword",)

    def retrieve(self, question, method="hybrid", top_k=5):
        """Retrieve passages with the selected method."""

        method = method.lower()

        if method not in RETRIEVAL_METHODS:
            raise PipelineError(f"Unknown retrieval method: {method}")

        if method not in self.available_methods:
            raise PipelineError(
                f"{method.title()} retrieval is unavailable because the "
                "embedding index was not built. Use keyword retrieval."
            )

        search = getattr(self.retriever, f"{method}_search")
        return search(question, top_k=top_k)

    def ask(self, question, generator, method="hybrid", top_k=5):
        """Run retrieval, generation, citation checks, and evidence checks."""

        started = time.perf_counter()
        passages = self.retrieve(question, method, top_k)
        result = generator.generate_answer(question, passages)

        abstained = is_abstention(result["answer"])
        evidence_check = None

        # A refusal makes no factual claim, so there is nothing to verify.
        if not abstained:
            evidence_check = self.checker.check_answer(
                result["answer"], [p["text"] for p in passages]
            )

        return {
            **result,
            "retrieval_method": method.lower(),
            "passages": passages,
            "abstained": abstained,
            "evidence_check": evidence_check,
            "elapsed_seconds": time.perf_counter() - started,
        }
