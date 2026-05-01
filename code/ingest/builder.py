"""Build the LanceDB index from data/{hackerrank,claude,visa}/.

One-shot script: parse → chunk → embed → write LanceDB table → build FTS index.
On subsequent runs the index is reused unless --rebuild is passed.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import lancedb
import pyarrow as pa
import tiktoken
from openai import OpenAI

import config
from ingest.chunker import Chunk, chunk_doc
from ingest.parser import iter_docs

EMBED_BATCH = 96
# text-embedding-3-large hard limit is 8192 tokens. Leave headroom.
MAX_EMBED_TOKENS = 8000
_TOKENIZER = tiktoken.get_encoding("cl100k_base")


def _truncate_to_tokens(text: str, max_tokens: int = MAX_EMBED_TOKENS) -> str:
    """Clamp `text` to at most `max_tokens` cl100k tokens. Cheap and lossy on rare long chunks."""
    tokens = _TOKENIZER.encode(text, disallowed_special=())
    if len(tokens) <= max_tokens:
        return text
    return _TOKENIZER.decode(tokens[:max_tokens])


def _make_schema() -> pa.Schema:
    return pa.schema([
        pa.field("chunk_id", pa.string()),
        pa.field("path", pa.string()),
        pa.field("company", pa.string()),
        pa.field("product_area", pa.string()),
        pa.field("title", pa.string()),
        pa.field("section_title", pa.string()),
        pa.field("breadcrumbs", pa.list_(pa.string())),
        pa.field("source_url", pa.string()),
        pa.field("last_updated", pa.string()),
        pa.field("text", pa.string()),
        pa.field("vector", pa.list_(pa.float32(), config.EMBED_DIM)),
        pa.field("char_start", pa.int32()),
        pa.field("char_end", pa.int32()),
    ])


def _embed_batch(client: OpenAI, texts: list[str]) -> list[list[float]]:
    """Embed a batch with retry."""
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            resp = client.embeddings.create(
                model=config.OPENAI_EMBED_MODEL,
                input=texts,
                encoding_format="float",
            )
            return [d.embedding for d in resp.data]
        except Exception as e:  # noqa: BLE001
            last_err = e
            sleep_for = 1.5 ** attempt
            sys.stderr.write(f"  embedding retry {attempt + 1}/4 after {sleep_for:.1f}s: {e}\n")
            time.sleep(sleep_for)
    raise RuntimeError(f"embedding failed after retries: {last_err}")


def _row_for(chunk: Chunk, vector: list[float]) -> dict:
    return {
        "chunk_id": chunk.chunk_id,
        "path": chunk.path,
        "company": chunk.company,
        "product_area": chunk.product_area,
        "title": chunk.title,
        "section_title": chunk.section_title,
        "breadcrumbs": chunk.breadcrumbs,
        "source_url": chunk.source_url,
        "last_updated": chunk.last_updated,
        "text": chunk.text,
        "vector": vector,
        "char_start": chunk.char_start,
        "char_end": chunk.char_end,
    }


def _embed_input_for(chunk: Chunk) -> str:
    """Prepend lightweight context so embeddings carry topic/company info."""
    bc = " > ".join(chunk.breadcrumbs) if chunk.breadcrumbs else ""
    header = f"[{chunk.company}] {chunk.title}"
    if bc:
        header += f" ({bc})"
    if chunk.section_title and chunk.section_title != chunk.title:
        header += f" - {chunk.section_title}"
    return _truncate_to_tokens(f"{header}\n\n{chunk.text}")


def build_index(force: bool = False) -> None:
    """Build (or rebuild) the LanceDB table + FTS index. Idempotent unless force=True."""
    config.ensure_dirs()

    if force and config.LANCE_DIR.exists():
        shutil.rmtree(config.LANCE_DIR)
    config.LANCE_DIR.mkdir(parents=True, exist_ok=True)

    db = lancedb.connect(str(config.LANCE_DIR))
    if config.LANCE_TABLE in db.table_names() and not force:
        sys.stderr.write(f"Table {config.LANCE_TABLE!r} already exists. Use --rebuild to overwrite.\n")
        return

    if not os.getenv("OPENAI_API_KEY"):
        sys.stderr.write("OPENAI_API_KEY missing; cannot build index.\n")
        sys.exit(2)
    client = OpenAI()

    print("Parsing + chunking corpus...", flush=True)
    chunks: list[Chunk] = []
    doc_count = 0
    for doc in iter_docs():
        doc_count += 1
        for ch in chunk_doc(doc):
            chunks.append(ch)
    print(f"  {doc_count} docs -> {len(chunks)} chunks", flush=True)
    if not chunks:
        sys.stderr.write("No chunks produced; aborting.\n")
        sys.exit(1)

    print("Embedding (text-embedding-3-large, batch=%d)..." % EMBED_BATCH, flush=True)
    schema = _make_schema()
    if config.LANCE_TABLE in db.table_names():
        db.drop_table(config.LANCE_TABLE)
    table = db.create_table(config.LANCE_TABLE, schema=schema, mode="overwrite")

    rows_buffer: list[dict] = []
    for i in range(0, len(chunks), EMBED_BATCH):
        batch = chunks[i:i + EMBED_BATCH]
        inputs = [_embed_input_for(c) for c in batch]
        vectors = _embed_batch(client, inputs)
        for ch, v in zip(batch, vectors):
            rows_buffer.append(_row_for(ch, v))
        if len(rows_buffer) >= 500:
            table.add(rows_buffer)
            rows_buffer = []
        print(f"  embedded {min(i + EMBED_BATCH, len(chunks))}/{len(chunks)}", flush=True)
    if rows_buffer:
        table.add(rows_buffer)

    print("Building FTS index on `text`...", flush=True)
    table.create_fts_index("text", replace=True)

    # Manifest.
    manifest = {
        "table": config.LANCE_TABLE,
        "embed_model": config.OPENAI_EMBED_MODEL,
        "embed_dim": config.EMBED_DIM,
        "doc_count": doc_count,
        "chunk_count": len(chunks),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    config.MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    print(f"Manifest written to {config.MANIFEST_PATH}", flush=True)
    print(f"Index ready at {config.LANCE_DIR}", flush=True)
