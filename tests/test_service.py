"""Offline unit and API tests for chunker, vector store caching, and /ask contract."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.chunker import Chunk, load_and_chunk_documents
from app.main import create_app
from app.rag import LLMAnswer, RAGPipeline
from app.vector_store import VectorStore

DOCS_DIR = Path(__file__).resolve().parent.parent / "documents"


class FakeEmbedder:
    """Deterministic local embedder for fast offline testing."""

    model_name = "fake-embedder-v1"

    def __init__(self) -> None:
        self.doc_calls = 0

    @staticmethod
    def _encode(text: str) -> np.ndarray:
        lower = text.lower()
        # Simple 4D feature vector capturing topic buckets for deterministic tests.
        return np.array(
            [
                float("shipping" in lower or "standard delivery" in lower or "25 nis" in lower),
                float("באר שבע" in text or "שעות פתיחה" in text),
                float("zipper" in lower or "רוכסן" in text or "מעבדת התיקונים" in text),
                1.0,
            ],
            dtype=np.float32,
        )

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        self.doc_calls += 1
        return np.vstack([self._encode(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode(text)


class FakeGenerator:
    """Deterministic generator verifying grounding, language matching, and unanswerable flow."""

    def generate(self, question: str, passages: list[Chunk]) -> LLMAnswer:
        if "purchase price" in question.lower():
            return LLMAnswer(
                answer="The store documents do not state the purchase price of the Ridgeline Aravah 2 tent.",
                answerable=False,
                used_source_indices=[],
            )
        if "zipper" in question.lower():
            for idx, chunk in enumerate(passages, start=1):
                if chunk.document == "he_03_repair_lab.md" and "90" in chunk.text:
                    return LLMAnswer(
                        answer="Replacing a zipper at the repair lab costs 90 NIS.",
                        answerable=True,
                        used_source_indices=[idx],
                    )
        return LLMAnswer(
            answer="Standard delivery costs 25 NIS and is free for orders above 349 NIS.",
            answerable=True,
            used_source_indices=[1],
        )


def test_chunker_loads_all_12_documents_with_breadcrumbs() -> None:
    chunks = load_and_chunk_documents(DOCS_DIR)
    docs = {c.document for c in chunks}
    assert len(docs) == 12
    assert len(chunks) > 50

    # Verify both Hebrew "מחירון" (Price list) sections keep their distinct parent document titles.
    repair_prices = [
        c for c in chunks if c.document == "he_03_repair_lab.md" and "מחירון" in c.heading_path
    ]
    rental_prices = [
        c for c in chunks if c.document == "he_04_gear_rental.md" and "מחירון" in c.heading_path
    ]
    assert len(repair_prices) == 1
    assert "מעבדת התיקונים" in repair_prices[0].text
    assert "90 ₪" in repair_prices[0].text

    assert len(rental_prices) == 1
    assert "השכרת ציוד" in rental_prices[0].text


def test_vector_store_caches_and_reuses_embeddings(tmp_path: Path) -> None:
    chunks = load_and_chunk_documents(DOCS_DIR)
    embedder = FakeEmbedder()

    store1 = VectorStore(embedder=embedder, cache_dir=tmp_path)
    store1.build_or_load(chunks)
    assert embedder.doc_calls == 1

    # Second load with identical corpus must hit disk cache without re-embedding.
    store2 = VectorStore(embedder=embedder, cache_dir=tmp_path)
    store2.build_or_load(chunks)
    assert embedder.doc_calls == 1
    assert store2.chunk_count == len(chunks)


def test_api_contract_answerable_cross_lingual_and_unanswerable(tmp_path: Path) -> None:
    chunks = load_and_chunk_documents(DOCS_DIR)
    store = VectorStore(embedder=FakeEmbedder(), cache_dir=tmp_path)
    store.build_or_load(chunks)
    pipeline = RAGPipeline(vector_store=store, generator=FakeGenerator(), top_k=5)
    app = create_app(store=store, pipeline=pipeline)

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["indexed_documents"] == 12

        # Cross-lingual English question answered from Hebrew repair lab doc
        resp = client.post(
            "/ask",
            json={"question": "How much does it cost to replace a zipper at the repair lab?"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert set(data.keys()) == {"answer", "answerable", "sources"}
        assert data["answerable"] is True
        assert "90" in data["answer"]
        assert 1 <= len(data["sources"]) <= 5
        assert data["sources"][0]["document"] == "he_03_repair_lab.md"
        assert set(data["sources"][0].keys()) == {"document", "passage"}

        # Unanswerable question must return answerable=false and empty sources
        resp_unans = client.post(
            "/ask",
            json={"question": "What is the purchase price of the Ridgeline Aravah 2 tent?"},
        )
        assert resp_unans.status_code == 200
        unans = resp_unans.json()
        assert unans["answerable"] is False
        assert unans["sources"] == []

        # Blank question rejected with 422
        resp_empty = client.post("/ask", json={"question": "   "})
        assert resp_empty.status_code == 422
