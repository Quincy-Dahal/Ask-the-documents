"""Retry helper for transient Gemini API failures (rate limits, overloads)."""

from __future__ import annotations

import logging
import random
import time
from typing import Callable, TypeVar

T = TypeVar("T")

logger = logging.getLogger(__name__)

# 429 = rate limited (common on the free tier); 5xx = temporary server trouble.
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class UpstreamUnavailableError(RuntimeError):
    """Raised when the model API is still failing after all retries."""


def _status_code(exc: Exception) -> int | None:
    code = getattr(exc, "code", None)
    return code if isinstance(code, int) else None


def call_with_retry(
    fn: Callable[[], T],
    *,
    max_attempts: int = 4,
    base_delay: float = 1.0,
    max_delay: float = 16.0,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call fn(), retrying retryable API errors with exponential backoff and jitter.

    Non-retryable errors (for example 400 bad request or 404 unknown model) are
    raised straight away, because retrying them cannot help.
    """
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - filtered by status code below
            code = _status_code(exc)
            if code not in RETRYABLE_STATUS_CODES:
                raise
            if attempt == max_attempts:
                raise UpstreamUnavailableError(
                    f"Model API still unavailable after {max_attempts} attempts (HTTP {code})."
                ) from exc
            delay = min(max_delay, base_delay * 2 ** (attempt - 1))
            delay += random.uniform(0, delay / 2)
            logger.warning(
                "Gemini API returned HTTP %s (attempt %d/%d); retrying in %.1fs",
                code,
                attempt,
                max_attempts,
                delay,
            )
            sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover