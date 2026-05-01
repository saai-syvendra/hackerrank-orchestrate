"""Heading- and table-aware chunker for the markdown support corpus.

Rules:
- Never split inside an HTML <table>...</table> block.
- Prefer to split at heading boundaries (h2/h3).
- Target chunk ~ CHUNK_TARGET_TOKENS, with CHUNK_OVERLAP_TOKENS overlap.
- Tokens approximated as ceil(chars / APPROX_CHARS_PER_TOKEN). The agent never
  sees these counts; only used to bound chunk size.
- Redirect/stub docs (Document.is_redirect) are emitted as a single chunk.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator

import config
from ingest.parser import Document

_TARGET_CHARS = config.CHUNK_TARGET_TOKENS * config.APPROX_CHARS_PER_TOKEN
_OVERLAP_CHARS = config.CHUNK_OVERLAP_TOKENS * config.APPROX_CHARS_PER_TOKEN
_HARD_MAX_CHARS = _TARGET_CHARS * 2  # never exceed this even for atomic blocks

_TABLE_RE = re.compile(r"<table[^>]*>.*?</table>", re.DOTALL | re.IGNORECASE)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)


@dataclass
class Chunk:
    chunk_id: str
    path: str
    company: str
    product_area: str
    title: str
    section_title: str
    breadcrumbs: list[str]
    source_url: str
    last_updated: str
    text: str
    char_start: int
    char_end: int


def _split_atomic_blocks(body: str) -> list[tuple[str, bool]]:
    """Yield (segment, is_atomic) pairs. Atomic segments must NOT be re-split.
    Currently HTML <table> blocks are atomic.
    """
    segments: list[tuple[str, bool]] = []
    pos = 0
    for m in _TABLE_RE.finditer(body):
        if m.start() > pos:
            segments.append((body[pos:m.start()], False))
        segments.append((m.group(0), True))
        pos = m.end()
    if pos < len(body):
        segments.append((body[pos:], False))
    return segments


def _split_by_headings(text: str) -> list[tuple[str, str]]:
    """Return (section_title, section_text) pairs. First section may have empty title."""
    sections: list[tuple[str, str]] = []
    last_end = 0
    last_title = ""
    for m in _HEADING_RE.finditer(text):
        if m.start() > last_end:
            sections.append((last_title, text[last_end:m.start()]))
        last_title = m.group(2).strip()
        last_end = m.start()
    sections.append((last_title, text[last_end:]))
    return [(t, s) for t, s in sections if s.strip()]


def _split_long_section(text: str) -> list[str]:
    """Split a single section that's larger than _TARGET_CHARS, on paragraph boundaries.
    Avoid breaking mid-table.
    """
    out: list[str] = []
    segments = _split_atomic_blocks(text)
    buf = ""
    for seg, atomic in segments:
        if atomic:
            # If the table alone is huge, emit it as one chunk regardless of size.
            if len(buf) + len(seg) > _TARGET_CHARS and buf:
                out.append(buf)
                buf = ""
            buf += seg
            if len(buf) >= _TARGET_CHARS:
                out.append(buf)
                buf = ""
            continue
        # Non-atomic — split on blank lines.
        for para in re.split(r"\n{2,}", seg):
            para = para.strip()
            if not para:
                continue
            candidate = (buf + "\n\n" + para) if buf else para
            if len(candidate) > _TARGET_CHARS and buf:
                out.append(buf)
                # Carry overlap.
                tail = buf[-_OVERLAP_CHARS:] if _OVERLAP_CHARS else ""
                buf = (tail + "\n\n" + para).strip() if tail else para
            else:
                buf = candidate
    if buf.strip():
        out.append(buf)
    return out


def chunk_doc(doc: Document) -> Iterator[Chunk]:
    body = doc.body
    n = len(body)

    # Stub / redirect docs — emit one chunk with the title + body.
    if doc.is_redirect or n <= _TARGET_CHARS:
        yield Chunk(
            chunk_id=f"{doc.path}#0",
            path=doc.path,
            company=doc.company,
            product_area=doc.product_area,
            title=doc.title,
            section_title=doc.title,
            breadcrumbs=doc.breadcrumbs,
            source_url=doc.source_url,
            last_updated=doc.last_updated,
            text=body,
            char_start=0,
            char_end=n,
        )
        return

    sections = _split_by_headings(body)
    chunk_idx = 0
    cursor = 0
    for section_title, section_text in sections:
        # If the section itself fits, emit as one chunk.
        if len(section_text) <= _TARGET_CHARS:
            char_start = body.find(section_text, cursor)
            if char_start < 0:
                char_start = cursor
            char_end = char_start + len(section_text)
            cursor = char_end
            yield Chunk(
                chunk_id=f"{doc.path}#{chunk_idx}",
                path=doc.path,
                company=doc.company,
                product_area=doc.product_area,
                title=doc.title,
                section_title=section_title or doc.title,
                breadcrumbs=doc.breadcrumbs,
                source_url=doc.source_url,
                last_updated=doc.last_updated,
                text=section_text,
                char_start=char_start,
                char_end=char_end,
            )
            chunk_idx += 1
            continue

        # Otherwise split the section.
        for piece in _split_long_section(section_text):
            char_start = body.find(piece[: min(len(piece), 200)], cursor)
            if char_start < 0:
                char_start = cursor
            char_end = char_start + len(piece)
            cursor = max(cursor, char_end)
            yield Chunk(
                chunk_id=f"{doc.path}#{chunk_idx}",
                path=doc.path,
                company=doc.company,
                product_area=doc.product_area,
                title=doc.title,
                section_title=section_title or doc.title,
                breadcrumbs=doc.breadcrumbs,
                source_url=doc.source_url,
                last_updated=doc.last_updated,
                text=piece,
                char_start=char_start,
                char_end=char_end,
            )
            chunk_idx += 1
