"""Markdown heading-aware document chunker.

Splits help-centre Markdown documents by section headings (#, ##, ###) and
prepends the full heading breadcrumb to every chunk so short sections like
"## מחירון" (Price list) retain their document context (e.g. Repair Lab vs.
Gear Rental) during embedding and retrieval.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

HEADING_RE = re.compile(r"^(#{1,3})\s+(.*\S)\s*$")
DISCLAIMER_MARKERS = (
    "Tavor Trail Gear is a fictional company.",
    "תבור ציוד שטח היא חברה בדיונית.",
)


@dataclass(frozen=True)
class Chunk:
    """A single retrievable text passage with its source document name."""

    chunk_id: str
    document: str
    heading_path: str
    text: str


def _is_disclaimer_line(line: str) -> bool:
    stripped = line.strip().strip("*_")
    return any(marker in stripped for marker in DISCLAIMER_MARKERS)


def _split_long_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Fallback splitter for sections that exceed max_chars."""
    if len(text) <= max_chars:
        return [text]

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    pieces: list[str] = []
    current = ""

    for para in paragraphs:
        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                pieces.append(current)
            if len(para) <= max_chars:
                current = para
            else:
                # Character-window split with overlap for an unusually long paragraph.
                start = 0
                step = max(1, max_chars - overlap_chars)
                while start < len(para):
                    pieces.append(para[start : start + max_chars].strip())
                    start += step
                current = ""

    if current:
        pieces.append(current)

    return pieces


def chunk_markdown(
    document_name: str,
    content: str,
    *,
    max_chunk_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[Chunk]:
    """Split a Markdown document into contextual heading-aware chunks."""
    lines = content.splitlines()
    headings: dict[int, str] = {}
    body_lines: list[str] = []
    sections: list[tuple[str, str]] = []

    def flush_section() -> None:
        cleaned_lines = [ln for ln in body_lines if not _is_disclaimer_line(ln)]
        body = "\n".join(cleaned_lines).strip()
        if not body:
            return
        breadcrumb = " > ".join(headings[lvl] for lvl in sorted(headings))
        sections.append((breadcrumb, body))

    for line in lines:
        match = HEADING_RE.match(line)
        if match:
            flush_section()
            body_lines = []
            level = len(match.group(1))
            title = match.group(2).strip()
            headings[level] = title
            # Clear deeper heading levels whenever a higher-level heading appears.
            for deeper in [lvl for lvl in headings if lvl > level]:
                del headings[deeper]
        else:
            body_lines.append(line)

    flush_section()

    chunks: list[Chunk] = []
    for idx, (breadcrumb, body) in enumerate(sections):
        prefix = f"{breadcrumb}\n" if breadcrumb else ""
        budget = max(200, max_chunk_chars - len(prefix))
        for sub_idx, part in enumerate(_split_long_text(body, budget, overlap_chars)):
            chunk_text = f"{prefix}{part}".strip()
            chunks.append(
                Chunk(
                    chunk_id=f"{document_name}::{idx}.{sub_idx}",
                    document=document_name,
                    heading_path=breadcrumb,
                    text=chunk_text,
                )
            )

    return chunks


def load_and_chunk_documents(
    documents_dir: Path,
    *,
    max_chunk_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[Chunk]:
    """Load all .md files from documents_dir in sorted order and chunk them."""
    if not documents_dir.exists():
        raise FileNotFoundError(f"Documents directory not found: {documents_dir}")

    md_files = sorted(documents_dir.glob("*.md"))
    if not md_files:
        raise ValueError(f"No Markdown documents found in: {documents_dir}")

    all_chunks: list[Chunk] = []
    for path in md_files:
        text = path.read_text(encoding="utf-8")
        all_chunks.extend(
            chunk_markdown(
                path.name,
                text,
                max_chunk_chars=max_chunk_chars,
                overlap_chars=overlap_chars,
            )
        )
    return all_chunks
