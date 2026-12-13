"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_LLM_MODEL = "gemini-3.5-flash-lite"

load_dotenv(PROJECT_ROOT / ".env")


def _resolve_path(value: str) -> Path:
    """Treat relative paths as relative to the project root, not the CWD."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the Ask the Documents service."""

    gemini_api_key: str
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    llm_model: str = DEFAULT_LLM_MODEL
    documents_dir: Path = PROJECT_ROOT / "documents"
    cache_dir: Path = PROJECT_ROOT / ".cache"
    top_k: int = 5
    max_chunk_chars: int = 1200
    chunk_overlap_chars: int = 150

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            embedding_model=os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip(),
            llm_model=os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL).strip(),
            documents_dir=_resolve_path(os.getenv("DOCUMENTS_DIR", "documents")),
            cache_dir=_resolve_path(os.getenv("CACHE_DIR", ".cache")),
            top_k=int(os.getenv("TOP_K", "5")),
            max_chunk_chars=int(os.getenv("MAX_CHUNK_CHARS", "1200")),
            chunk_overlap_chars=int(os.getenv("CHUNK_OVERLAP_CHARS", "150")),
        )
