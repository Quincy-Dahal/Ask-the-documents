"""Tests for retry/backoff, 503 mapping, config path resolution and eval scoring."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import DEFAULT_LLM_MODEL, PROJECT_ROOT, Settings
from app.main import create_app
from app.retry import UpstreamUnavailableError, call_with_retry
from eval import answer_contains_facts, expected_facts


class FakeAPIError(Exception):
    """Mimics google.genai.errors.APIError, which exposes an integer `.code`."""

    def __init__(self, code: int) -> None:
        super().__init__(f"HTTP {code}")
        self.code = code


def test_retry_recovers_from_transient_rate_limit() -> None:
    calls = {"n": 0}
    delays: list[float] = []

    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise FakeAPIError(429)
        return "ok"

    assert call_with_retry(flaky, sleep=delays.append) == "ok"
    assert calls["n"] == 3
    assert len(delays) == 2
    assert delays[1] > delays[0] * 0.9  # backoff grows


def test_retry_gives_up_with_upstream_error() -> None:
    def always_429() -> None:
        raise FakeAPIError(429)

    with pytest.raises(UpstreamUnavailableError):
        call_with_retry(always_429, max_attempts=3, sleep=lambda _: None)


def test_non_retryable_error_is_raised_immediately() -> None:
    calls = {"n": 0}

    def not_found() -> None:
        calls["n"] += 1
        raise FakeAPIError(404)

    with pytest.raises(FakeAPIError):
        call_with_retry(not_found, sleep=lambda _: None)
    assert calls["n"] == 1


class _BusyPipeline:
    def ask(self, question: str):
        raise UpstreamUnavailableError("rate limited")


class _BrokenPipeline:
    def ask(self, question: str):
        raise RuntimeError("secret internal detail")


class _DummyStore:
    chunk_count = 0
    document_count = 0


def test_rate_limit_returns_503_with_retry_after() -> None:
    app = create_app(store=_DummyStore(), pipeline=_BusyPipeline())  # type: ignore[arg-type]
    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": "How much is delivery?"})
    assert resp.status_code == 503
    assert resp.headers.get("retry-after") == "10"


def test_internal_error_does_not_leak_details() -> None:
    app = create_app(store=_DummyStore(), pipeline=_BrokenPipeline())  # type: ignore[arg-type]
    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": "How much is delivery?"})
    assert resp.status_code == 500
    assert "secret internal detail" not in resp.text


def test_paths_resolve_from_project_root_not_cwd(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)  # simulate starting the server from another folder
    monkeypatch.delenv("DOCUMENTS_DIR", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    settings = Settings.from_env()
    assert settings.documents_dir == PROJECT_ROOT / "documents"
    assert settings.documents_dir.is_dir()
    assert settings.llm_model == DEFAULT_LLM_MODEL
    assert Settings(gemini_api_key="x").llm_model == DEFAULT_LLM_MODEL


def test_eval_fact_extraction_ignores_side_notes() -> None:
    assert expected_facts("30 days from delivery. (Non-members have 14 days.)") == ["30"]
    assert expected_facts("90 NIS. Note: this answer exists only in a Hebrew document.") == ["90"]
    assert answer_contains_facts("פתוח 9:30 עד 19:00", ["9:30", "19:00"])
    assert not answer_contains_facts("It costs 250 NIS.", ["25"])