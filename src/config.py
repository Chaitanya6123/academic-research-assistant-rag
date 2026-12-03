"""
Central configuration for the application and command-line scripts.

Values come from environment variables, optionally loaded from a local
.env file (see .env.example). Secrets are never hard-coded.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Repository root: this file lives in <root>/src/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _read_int(name, default):
    """Read a positive integer setting, with a clear error if malformed."""

    raw = os.getenv(name, "").strip()

    if not raw:
        return default

    if not raw.isdigit() or int(raw) <= 0:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}.")

    return int(raw)


def _read_ratio(name, default):
    """Read a number between 0 and 1."""

    raw = os.getenv(name, "").strip()

    if not raw:
        return default

    try:
        value = float(raw)
    except ValueError:
        value = -1.0

    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1, got {raw!r}.")

    return value


@dataclass(frozen=True)
class Settings:
    """Runtime settings shared by the UI and scripts."""

    llm_model: str
    embedding_model: str
    top_k: int
    evidence_threshold: float
    papers_directory: Path


def load_settings():
    """Load .env (without overriding real variables) and return settings."""

    load_dotenv(PROJECT_ROOT / ".env")

    papers = Path(os.getenv("PAPERS_DIR") or "data/papers")

    # Relative paths are resolved from the repository root.
    if not papers.is_absolute():
        papers = PROJECT_ROOT / papers

    return Settings(
        llm_model=os.getenv("LLM_MODEL") or "gpt-4o-mini",
        embedding_model=(
            os.getenv("EMBEDDING_MODEL")
            or "sentence-transformers/all-MiniLM-L6-v2"
        ),
        top_k=_read_int("TOP_K", 5),
        evidence_threshold=_read_ratio("EVIDENCE_THRESHOLD", 0.25),
        papers_directory=papers,
    )
