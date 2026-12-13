"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the Ask the Documents service."""

    gemini_api_key: str
    embedding_model: str = "gemini-embedding-001"
    llm_model: str = "gemini-3.5-flash-lite"
    documents_dir: Path = Path("documents")
    cache_dir: Path = Path(".cache")
    top_k: int = 5
    max_chunk_chars: int = 1200
    chunk_overlap_chars: int = 150

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            embedding_model=os.getenv("EMBEDDING_MODEL", "gemini-embedding-001").strip(),
            llm_model=os.getenv("LLM_MODEL", "gemini-3.5-flash").strip(),
            documents_dir=Path(os.getenv("DOCUMENTS_DIR", "documents")),
            cache_dir=Path(os.getenv("CACHE_DIR", ".cache")),
            top_k=int(os.getenv("TOP_K", "5")),
            max_chunk_chars=int(os.getenv("MAX_CHUNK_CHARS", "1200")),
            chunk_overlap_chars=int(os.getenv("CHUNK_OVERLAP_CHARS", "150")),
        )
