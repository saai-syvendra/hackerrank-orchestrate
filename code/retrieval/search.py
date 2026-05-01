"""Hybrid retrieval: BM25 + dense (OpenAI text-embedding-3-large), fused via RRF,
optionally reranked with Cohere. Disk-cached for determinism.
"""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import lancedb
from openai import OpenAI

import config
from retrieval.filters import filters_to_sql
from schema import Hit, Filters


_QUERY_EMBED_CACHE = config.CACHE_DIR / "query_embeddings.json"
_RERANK_CACHE = config.CACHE_DIR / "rerank_scores.json"

# After the first rerank failure we stop re-trying within this process; the user
# can re-enable by fixing COHERE_RERANK_MODEL / COHERE_BASE_URL and rerunning.
_RERANK_DISABLED: bool = False


def _load_json(p: Path) -> dict:
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def _save_json(p: Path, data: dict) -> None:
    """Atomic write. Resilient to a missing parent dir; never raises to the caller."""
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(p)
    except Exception as e:
        import sys
        sys.stderr.write(f"  warn: cache write to {p.name} failed (continuing): {e}\n")


@lru_cache(maxsize=1)
def _openai_client() -> OpenAI:
    return OpenAI()


@lru_cache(maxsize=1)
def _cohere_client():
    import cohere
    return cohere.ClientV2(
        api_key=os.environ["COHERE_API_KEY"],
        base_url=os.getenv("COHERE_BASE_URL") or None,
    )


@lru_cache(maxsize=1)
def _table():
    db = lancedb.connect(str(config.LANCE_DIR))
    return db.open_table(config.LANCE_TABLE)


def _embed_query(query: str) -> list[float]:
    key = hashlib.sha256((config.OPENAI_EMBED_MODEL + "::" + query).encode("utf-8")).hexdigest()
    cache = _load_json(_QUERY_EMBED_CACHE)
    if key in cache:
        return cache[key]
    resp = _openai_client().embeddings.create(
        model=config.OPENAI_EMBED_MODEL,
        input=[query],
        encoding_format="float",
    )
    vec = resp.data[0].embedding
    cache[key] = vec
    _save_json(_QUERY_EMBED_CACHE, cache)
    return vec


def _row_to_hit(row: dict, score: float) -> Hit:
    text = row.get("text", "") or ""
    snippet = text[:600] + ("..." if len(text) > 600 else "")
    return Hit(
        path=row.get("path", ""),
        company=row.get("company", ""),
        product_area=row.get("product_area", ""),
        title=row.get("title", ""),
        breadcrumbs=list(row.get("breadcrumbs", []) or []),
        source_url=row.get("source_url", "") or "",
        snippet=snippet,
        score=float(score),
        char_start=int(row.get("char_start", 0) or 0),
        char_end=int(row.get("char_end", 0) or 0),
    )


def _rrf_fuse(
    fts_rows: list[dict],
    vec_rows: list[dict],
    k: int = config.RRF_K,
) -> list[tuple[dict, float]]:
    """Reciprocal-rank fusion. Returns deterministic ordering by (score desc, chunk_id asc)."""
    scores: dict[str, float] = {}
    rows_by_id: dict[str, dict] = {}
    for rank, row in enumerate(fts_rows, start=1):
        cid = row["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + config.HYBRID_FTS_WEIGHT / (k + rank)
        rows_by_id[cid] = row
    for rank, row in enumerate(vec_rows, start=1):
        cid = row["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + config.HYBRID_VECTOR_WEIGHT / (k + rank)
        rows_by_id[cid] = row
    fused = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [(rows_by_id[cid], s) for cid, s in fused]


def _cohere_rerank(query: str, candidates: list[dict], top_n: int) -> list[tuple[dict, float]]:
    """Run Cohere rerank on candidates. Disk-cached on (query, candidate_ids).

    On first failure (404 deployment-not-found, auth error, etc.) we set a
    process-level disable flag so subsequent searches skip Cohere and use the
    RRF order directly. Restart the process after fixing config to re-enable.
    """
    global _RERANK_DISABLED
    if not candidates:
        return []
    cand_ids = [c["chunk_id"] for c in candidates]
    cache_key = hashlib.sha256(
        (config.COHERE_RERANK_MODEL + "::" + query + "::" + ",".join(sorted(cand_ids))).encode("utf-8")
    ).hexdigest()
    cache = _load_json(_RERANK_CACHE)
    if cache_key in cache:
        order = cache[cache_key]
    elif _RERANK_DISABLED:
        order = [(i, 1.0 / (1 + i)) for i in range(min(top_n, len(candidates)))]
    else:
        try:
            client = _cohere_client()
            docs = [(c.get("title", "") + "\n\n" + c.get("text", ""))[:8000] for c in candidates]
            resp = client.rerank(
                model=config.COHERE_RERANK_MODEL,
                query=query,
                documents=docs,
                top_n=min(top_n, len(docs)),
            )
            # ClientV2 returns .results with .index and .relevance_score
            order = [(r.index, float(r.relevance_score)) for r in resp.results]
            cache[cache_key] = order
            _save_json(_RERANK_CACHE, cache)
        except Exception as e:
            import sys
            sys.stderr.write(
                "  Cohere rerank disabled for this run; falling back to RRF.\n"
                f"  Cause: {type(e).__name__}: {str(e)[:200]}\n"
                f"  Hint: COHERE_RERANK_MODEL is currently {config.COHERE_RERANK_MODEL!r}; "
                "for Azure-hosted Cohere, set this to your deployment name.\n"
            )
            _RERANK_DISABLED = True
            order = [(i, 1.0 / (1 + i)) for i in range(min(top_n, len(candidates)))]
    return [(candidates[i], score) for i, score in order if i < len(candidates)]


def search(
    query: str,
    *,
    filters: dict | Filters | None = None,
    top_k: int = config.DEFAULT_TOP_K,
    rerank_candidates: int = config.DEFAULT_RERANK_CANDIDATES,
    score_threshold: float = config.DEFAULT_SCORE_THRESHOLD,
    rerank: bool = True,
) -> list[Hit]:
    """Hybrid BM25 + dense, RRF fused, optional Cohere rerank.

    Determinism: query embedding + rerank scores are disk-cached. Tie-breaking is
    deterministic on chunk_id ascending.
    """
    if not query.strip():
        return []
    tbl = _table()
    where_sql = filters_to_sql(filters)

    # FTS arm.
    fts = tbl.search(query, query_type="fts").limit(rerank_candidates)
    if where_sql:
        fts = fts.where(where_sql)
    fts_rows = fts.to_list()

    # Vector arm.
    vec = tbl.search(_embed_query(query), query_type="vector").limit(rerank_candidates)
    if where_sql:
        vec = vec.where(where_sql)
    vec_rows = vec.to_list()

    fused = _rrf_fuse(fts_rows, vec_rows)
    if not fused:
        return []
    candidate_rows = [row for row, _ in fused[:rerank_candidates]]

    if rerank:
        reranked = _cohere_rerank(query, candidate_rows, top_n=top_k)
        results = [_row_to_hit(r, s) for r, s in reranked]
    else:
        results = [_row_to_hit(r, s) for r, s in fused[:top_k]]

    if score_threshold > 0:
        results = [h for h in results if h.score >= score_threshold]
    return results
