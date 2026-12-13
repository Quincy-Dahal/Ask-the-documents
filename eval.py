"""Stretch item (a): Evaluation script for Ask the Documents.

Runs every question in questions.json against either a running server
(--url http://127.0.0.1:8000) or in-process (--in-process), checks answerability
and source-document retrieval, and prints a summary score plus a Markdown table
you can paste directly into README.md.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import httpx


NUMBER_RE = re.compile(r"\d+(?::\d+)?")


def expected_facts(expected_answer: str) -> list[str]:
    """Pull the key figures (prices, days, times) out of an expected answer.

    Text in parentheses and anything after "Note:" is extra context for the
    reader, not something the system must say, so it is ignored.
    """
    core = re.sub(r"\([^)]*\)", " ", expected_answer)
    core = core.split("Note:")[0]
    return NUMBER_RE.findall(core)


def answer_contains_facts(answer: str, facts: list[str]) -> bool:
    """True if every expected figure appears as a whole number/time in the answer."""
    found = set(NUMBER_RE.findall(answer.replace(",", "")))
    return all(fact in found for fact in facts)


def _query_http(base_url: str, question: str) -> dict[str, Any]:
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(f"{base_url.rstrip('/')}/ask", json={"question": question})
        resp.raise_for_status()
        return resp.json()


def _query_in_process(pipeline: Any, question: str) -> dict[str, Any]:
    return pipeline.ask(question).model_dump()


def evaluate(
    questions_path: Path,
    *,
    base_url: str | None = None,
    in_process: bool = False,
) -> int:
    questions = json.loads(questions_path.read_text(encoding="utf-8"))

    pipeline = None
    if in_process:
        from app.config import Settings
        from app.main import build_pipeline

        _, pipeline = build_pipeline(Settings.from_env())

    rows: list[dict[str, Any]] = []
    answerable_hits = 0
    source_hits = 0
    top1_source_hits = 0
    content_hits = 0

    for item in questions:
        qid = item["id"]
        question = item["question"]
        expected_answerable = item["answerable"]
        expected_doc = item["source_document"]

        start = time.perf_counter()
        if in_process:
            result = _query_in_process(pipeline, question)
        else:
            assert base_url is not None
            result = _query_http(base_url, question)
        latency_ms = int((time.perf_counter() - start) * 1000)

        got_answerable = bool(result.get("answerable"))
        got_sources = [s["document"] for s in result.get("sources", [])]
        got_answer = result.get("answer", "")

        answerable_ok = got_answerable == expected_answerable
        if expected_answerable:
            source_ok = expected_doc in got_sources
            top1_ok = bool(got_sources) and got_sources[0] == expected_doc
            facts = expected_facts(item["expected_answer"])
            content_ok = answerable_ok and answer_contains_facts(got_answer, facts)
        else:
            source_ok = len(got_sources) == 0
            top1_ok = source_ok
            facts = []
            content_ok = answerable_ok  # correct behaviour is to abstain

        answerable_hits += int(answerable_ok)
        source_hits += int(source_ok)
        top1_source_hits += int(top1_ok)
        content_hits += int(content_ok)

        rows.append(
            {
                "id": qid,
                "language": item["language"],
                "question": question,
                "expected_answer": item["expected_answer"],
                "actual_answer": got_answer,
                "expected_doc": expected_doc or "—",
                "got_docs": ", ".join(got_sources) if got_sources else "—",
                "answerable_ok": answerable_ok,
                "source_ok": source_ok,
                "content_ok": content_ok,
                "facts": facts,
                "latency_ms": latency_ms,
            }
        )

    total = len(rows)
    print(f"\nEvaluation Results ({total} questions)")
    print("=" * 72)
    for row in rows:
        status = "PASS" if _row_ok(row) else "CHECK"
        print(
            f"[{status}] {row['id']} ({row['language']}, {row['latency_ms']} ms)\n"
            f"  Q: {row['question']}\n"
            f"  Expected: {row['expected_answer']}\n"
            f"  Actual:   {row['actual_answer']}\n"
            f"  Facts:    expected {row['facts'] or '(abstain)'} -> {'found' if row['content_ok'] else 'MISSING'}\n"
            f"  Source:   expected={row['expected_doc']} | got={row['got_docs']}\n"
        )

    print("-" * 72)
    print(f"Answerable accuracy : {answerable_hits}/{total}")
    print(f"Source doc hit@5    : {source_hits}/{total}")
    print(f"Source doc hit@1    : {top1_source_hits}/{total}")
    print(f"Answer content      : {content_hits}/{total}  (expected figures present)")
    print("-" * 72)

    print("\nMarkdown table for README.md:\n")
    print("| ID | Lang | Question | System Answer | Source Doc | Correct? |")
    print("|---|---|---|---|---|---|")
    for row in rows:
        safe_q = row["question"].replace("|", "\\|")
        safe_a = row["actual_answer"].replace("\n", " ").replace("|", "\\|")
        verdict = "Yes" if _row_ok(row) else "Review"
        print(
            f"| {row['id']} | {row['language']} | {safe_q} | {safe_a} | {row['got_docs']} | {verdict} |"
        )

    return 0 if all(_row_ok(row) for row in rows) else 1


def _row_ok(row: dict[str, Any]) -> bool:
    return bool(row["answerable_ok"] and row["source_ok"] and row["content_ok"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the Ask the Documents service.")
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("questions.json"),
        help="Path to questions.json (default: questions.json).",
    )
    parser.add_argument(
        "--url",
        type=str,
        default="http://127.0.0.1:8000",
        help="Base URL of the running FastAPI service (default: http://127.0.0.1:8000).",
    )
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Run directly against the RAGPipeline without starting uvicorn.",
    )
    args = parser.parse_args()
    sys.exit(
        evaluate(
            args.questions,
            base_url=None if args.in_process else args.url,
            in_process=args.in_process,
        )
    )


if __name__ == "__main__":
    main()