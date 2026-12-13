"""RAG pipeline: retrieve relevant passages and generate a grounded answer."""

from __future__ import annotations

import logging
from typing import Protocol

from pydantic import BaseModel, Field

from app.chunker import Chunk
from app.config import DEFAULT_LLM_MODEL
from app.retry import call_with_retry
from app.schemas import AskResponse, Source
from app.vector_store import VectorStore

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the customer-support assistant for Tavor Trail Gear, an outdoor equipment store.

Answer the customer's question using ONLY the numbered document passages provided below.

Rules you must strictly follow:
1. Grounding: Use ONLY facts explicitly stated in the provided passages. Never invent prices, policies, hours, or details that are not in the passages.
2. Language: Always write `answer` in the EXACT same language as the customer's question (English if the question is in English, Hebrew if the question is in Hebrew), even when the relevant passage is in the other language.
3. Unanswerable questions: If the passages contain NONE of the information the question asks for, set `answerable` to false, set `used_source_indices` to an empty list [], and explain clearly in the question's language that the store documents do not contain that information. Do NOT guess.
4. Partly answerable questions: If the question has several parts and the passages answer at least one of them, set `answerable` to true, answer the parts you can, and state plainly which part the store documents do not cover. Never fill the missing part with a guess.
5. Conciseness: Keep `answer` short, direct, and helpful (1 to 3 sentences). Include all specific numbers, currencies, or conditions asked for.
6. Citations: When `answerable` is true, return `used_source_indices` containing the 1-based numbers of ONLY the passages you actually relied on, ordered most relevant first (at most 5).
"""


class LLMAnswer(BaseModel):
    """Structured JSON schema returned by the LLM."""

    answer: str = Field(..., description="Short answer in the same language as the question.")
    answerable: bool = Field(..., description="True only if the passages contain the answer.")
    used_source_indices: list[int] = Field(
        default_factory=list,
        description="1-based indices of passages used, best first (empty if unanswerable).",
    )


class AnswerGenerator(Protocol):
    """Minimal LLM interface so the RAG pipeline is easy to test or swap."""

    def generate(self, question: str, passages: list[Chunk]) -> LLMAnswer:
        ...


class GeminiAnswerGenerator:
    """Grounded structured-output generator backed by Gemini Flash (free tier)."""

    def __init__(self, api_key: str, model_name: str = DEFAULT_LLM_MODEL) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required to generate answers.")
        from google import genai

        self.model_name = model_name
        self._client = genai.Client(api_key=api_key)

    def generate(self, question: str, passages: list[Chunk]) -> LLMAnswer:
        from google.genai import types

        formatted_passages = "\n\n".join(
            f"[{idx}] Document: {chunk.document}\n{chunk.text}"
            for idx, chunk in enumerate(passages, start=1)
        )
        user_prompt = (
            f"Customer question:\n{question}\n\n"
            f"Retrieved document passages:\n{formatted_passages}"
        )

        response = call_with_retry(
            lambda: self._client.models.generate_content(
                model=self.model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=LLMAnswer,
                ),
            )
        )

        if getattr(response, "parsed", None) is not None and isinstance(response.parsed, LLMAnswer):
            return response.parsed
        return LLMAnswer.model_validate_json(response.text)


class RAGPipeline:
    """Coordinates retrieval from the vector store and grounded answer generation."""

    def __init__(
        self,
        vector_store: VectorStore,
        generator: AnswerGenerator,
        *,
        top_k: int = 5,
    ) -> None:
        self._vector_store = vector_store
        self._generator = generator
        self._top_k = min(max(1, top_k), 5)

    def ask(self, question: str) -> AskResponse:
        cleaned_question = question.strip()
        retrieved = self._vector_store.search(cleaned_question, top_k=self._top_k)
        passages = [chunk for chunk, _score in retrieved]

        llm_result = self._generator.generate(cleaned_question, passages)

        if not llm_result.answerable:
            return AskResponse(
                answer=llm_result.answer.strip(),
                answerable=False,
                sources=[],
            )

        selected_sources: list[Source] = []
        seen_indices: set[int] = set()
        for one_based_idx in llm_result.used_source_indices:
            zero_based_idx = one_based_idx - 1
            if 0 <= zero_based_idx < len(passages) and zero_based_idx not in seen_indices:
                seen_indices.add(zero_based_idx)
                chunk = passages[zero_based_idx]
                selected_sources.append(Source(document=chunk.document, passage=chunk.text))
            if len(selected_sources) >= 5:
                break

        # Fallback: the model said answerable=true but gave no valid passage indices.
        # We still cite the top retrieved chunk so `sources` is never empty for an
        # answer, but log it: this citation was chosen by retrieval, not by the model.
        if not selected_sources and passages:
            logger.warning(
                "LLM marked question answerable but cited no valid passages "
                "(indices=%s); falling back to top retrieved chunk %s",
                llm_result.used_source_indices,
                passages[0].chunk_id,
            )
            top_chunk = passages[0]
            selected_sources.append(Source(document=top_chunk.document, passage=top_chunk.text))

        return AskResponse(
            answer=llm_result.answer.strip(),
            answerable=True,
            sources=selected_sources,
        )