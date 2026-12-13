"""Lightweight NumPy vector store with disk caching and Gemini embeddings."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import numpy as np

from app.chunker import Chunk
from app.config import DEFAULT_EMBEDDING_MODEL
from app.retry import call_with_retry


class Embedder(Protocol):
    """Minimal embedding interface so the vector store is easy to test or swap."""

    model_name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return a 2D float32 array of shape (len(texts), dim)."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """Return a 1D float32 array of shape (dim,)."""
        ...


class GeminiEmbedder:
    """Multilingual embedder backed by the Gemini API (free tier)."""

    def __init__(self, api_key: str, model_name: str = DEFAULT_EMBEDDING_MODEL, batch_size: int = 20) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required to compute embeddings.")
        from google import genai

        self.model_name = model_name
        self.batch_size = batch_size
        self._client = genai.Client(api_key=api_key)

    def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        from google.genai import types

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            result = call_with_retry(
                lambda batch=batch: self._client.models.embed_content(
                    model=self.model_name,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
            )
            vectors.extend(embedding.values for embedding in result.embeddings)
        return vectors

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vectors = self._embed_batch(texts, task_type="RETRIEVAL_DOCUMENT")
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        vectors = self._embed_batch([text], task_type="RETRIEVAL_QUERY")
        return np.asarray(vectors[0], dtype=np.float32)


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return matrix / norms


def _normalize_vec(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def _compute_corpus_fingerprint(chunks: list[Chunk], model_name: str) -> str:
    hasher = hashlib.sha256()
    hasher.update(model_name.encode("utf-8"))
    for chunk in chunks:
        hasher.update(chunk.chunk_id.encode("utf-8"))
        hasher.update(chunk.text.encode("utf-8"))
    return hasher.hexdigest()


class VectorStore:
    """In-memory exact cosine similarity index with transparent on-disk caching."""

    def __init__(self, embedder: Embedder, cache_dir: Path | None = None) -> None:
        self._embedder = embedder
        self._cache_dir = cache_dir
        self._chunks: list[Chunk] = []
        self._embeddings: np.ndarray | None = None

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def document_count(self) -> int:
        return len({c.document for c in self._chunks})

    def build_or_load(self, chunks: list[Chunk]) -> None:
        """Load cached embeddings if the corpus and model match, otherwise embed and save."""
        fingerprint = _compute_corpus_fingerprint(chunks, self._embedder.model_name)

        if self._cache_dir is not None:
            meta_path = self._cache_dir / "index_meta.json"
            vec_path = self._cache_dir / "embeddings.npy"
            if meta_path.exists() and vec_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("fingerprint") == fingerprint:
                    self._chunks = [Chunk(**item) for item in meta["chunks"]]
                    self._embeddings = np.load(vec_path)
                    return

        raw_embeddings = self._embedder.embed_documents([c.text for c in chunks])
        normalized = _normalize_rows(raw_embeddings)

        self._chunks = list(chunks)
        self._embeddings = normalized

        if self._cache_dir is not None:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            meta_payload = {
                "fingerprint": fingerprint,
                "model_name": self._embedder.model_name,
                "chunks": [asdict(c) for c in self._chunks],
            }
            (self._cache_dir / "index_meta.json").write_text(
                json.dumps(meta_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            np.save(self._cache_dir / "embeddings.npy", self._embeddings)

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        """Return up to top_k (Chunk, cosine_similarity) pairs ordered best first."""
        if self._embeddings is None or not self._chunks:
            raise RuntimeError("Vector store is empty. Call build_or_load() first.")

        query_vec = _normalize_vec(self._embedder.embed_query(query))
        scores = self._embeddings @ query_vec
        k = min(top_k, len(self._chunks))
        top_indices = np.argsort(scores)[::-1][:k]
        return [(self._chunks[int(i)], float(scores[int(i)])) for i in top_indices]