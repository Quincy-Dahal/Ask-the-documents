"""FastAPI application entrypoint for Ask the Documents."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException

from app.chunker import load_and_chunk_documents
from app.config import Settings
from app.rag import GeminiAnswerGenerator, RAGPipeline
from app.retry import UpstreamUnavailableError
from app.schemas import AskRequest, AskResponse, HealthResponse
from app.vector_store import GeminiEmbedder, VectorStore

logger = logging.getLogger(__name__)


def build_pipeline(settings: Settings) -> tuple[VectorStore, RAGPipeline]:
    """Construct the vector store and RAG pipeline from runtime settings."""
    chunks = load_and_chunk_documents(
        settings.documents_dir,
        max_chunk_chars=settings.max_chunk_chars,
        overlap_chars=settings.chunk_overlap_chars,
    )
    embedder = GeminiEmbedder(
        api_key=settings.gemini_api_key,
        model_name=settings.embedding_model,
    )
    store = VectorStore(embedder=embedder, cache_dir=settings.cache_dir)
    store.build_or_load(chunks)

    generator = GeminiAnswerGenerator(
        api_key=settings.gemini_api_key,
        model_name=settings.llm_model,
    )
    pipeline = RAGPipeline(vector_store=store, generator=generator, top_k=settings.top_k)
    return store, pipeline


def create_app(
    *,
    settings: Settings | None = None,
    store: VectorStore | None = None,
    pipeline: RAGPipeline | None = None,
) -> FastAPI:
    """Application factory supporting dependency injection for tests."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if store is not None and pipeline is not None:
            app.state.store = store
            app.state.pipeline = pipeline
        else:
            active_settings = settings or Settings.from_env()
            built_store, built_pipeline = build_pipeline(active_settings)
            app.state.store = built_store
            app.state.pipeline = built_pipeline
        yield

    app = FastAPI(
        title="Ask the Documents — Tavor Trail Gear",
        description="Multilingual (English & Hebrew) RAG service over store help-centre policies.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        active_store: VectorStore = app.state.store
        return HealthResponse(
            status="ok",
            indexed_chunks=active_store.chunk_count,
            indexed_documents=active_store.document_count,
        )

    @app.post("/ask", response_model=AskResponse)
    def ask(payload: AskRequest) -> AskResponse:
        question = payload.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="Question must not be empty.")
        active_pipeline: RAGPipeline = app.state.pipeline
        try:
            return active_pipeline.ask(question)
        except UpstreamUnavailableError as exc:
            # Rate limited or model overloaded even after retries: tell the client to retry later.
            logger.warning("Upstream model unavailable: %s", exc)
            raise HTTPException(
                status_code=503,
                detail="The answering service is busy right now. Please try again shortly.",
                headers={"Retry-After": "10"},
            ) from exc
        except Exception as exc:
            # Log the full error server-side; never leak internals to the client.
            logger.exception("Unexpected error while answering question")
            raise HTTPException(
                status_code=500, detail="Failed to answer the question due to an internal error."
            ) from exc

    return app


app = create_app()