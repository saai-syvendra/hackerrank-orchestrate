"""The single retrieval tool exposed to the agent.

One tool, three modes (chosen by the `mode` argument):
  - "search": hybrid BM25+dense, RRF fused, Cohere reranked. Agent controls top_k, rerank, filters.
  - "read":   open the full body of a markdown article by path under data/.
  - "grep":   literal regex across the corpus for codes/IDs that paraphrasing misses.

Per the design doc, this is read-only — there is no write mode.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Literal, Optional

from langchain_core.tools import tool

from retrieval.reader import grep as _grep
from retrieval.reader import read_doc as _read_doc
from retrieval.search import search as _search


# Module-level state captured per-invocation so the pipeline / TUI can show citations.
_LAST_TRACE: list[dict] = []
_LIVE_CB: Optional[Callable[[dict], None]] = None


def reset_trace() -> None:
    _LAST_TRACE.clear()


def get_trace() -> list[dict]:
    return list(_LAST_TRACE)


def set_live_callback(cb: Optional[Callable[[dict], None]]) -> None:
    """Install a callback that fires the moment a tool invocation finishes.

    Pass ``None`` to clear. The callback receives the same dict shape that
    ``get_trace()`` returns: ``{"mode", "args", "result_summary"}``.
    """
    global _LIVE_CB
    _LIVE_CB = cb


def _record(mode: str, args: dict, result_summary: str) -> None:
    entry = {"mode": mode, "args": args, "result_summary": result_summary}
    _LAST_TRACE.append(entry)
    cb = _LIVE_CB
    if cb is not None:
        try:
            cb(entry)
        except Exception:  # noqa: BLE001
            # A misbehaving live consumer must not break the agent loop.
            pass


@tool(parse_docstring=True)
def support_kb(
    mode: Literal["search", "read", "grep"],
    query: str | None = None,
    path: str | None = None,
    company: str | None = None,
    product_area: str | None = None,
    top_k: int = 5,
    rerank: bool = True,
    score_threshold: float = 0.0,
    max_chars: int = 8000,
) -> str:
    """Read-only knowledge-base tool over the local support corpus under data/.

    Use mode="search" first for any question. Inspect the returned snippets and,
    if the snippet alone is not enough to answer accurately, call mode="read"
    with the path of the most relevant hit to fetch the full article body.
    Use mode="grep" only when the user's ticket contains a literal identifier
    (error code, order ID, phone number, exact phrase) that semantic search
    might paraphrase away.

    Args:
        mode: One of "search", "read", "grep".
        query: For search/grep: the query text or regex pattern.
        path: For read: relative path of an article under data/ (e.g. "data/visa/support.md").
        company: Optional filter for search/grep (one of "HackerRank", "Claude", "Visa").
        product_area: Optional product_area slug filter for search.
        top_k: For search: number of hits to return after reranking. Default 5; raise for
            broad recall, lower for tight precision. Hard cap is 15.
        rerank: For search: whether to apply Cohere rerank on top of RRF fusion. Default True.
        score_threshold: For search: minimum normalized score for a hit to be returned. 0.0 disables.
        max_chars: For read/grep: cap on characters returned. Default 8000.

    Returns:
        JSON string. For search: {"hits": [{path,title,product_area,breadcrumbs,source_url,score,snippet}, ...]}.
        For read: {"path","body","truncated","char_count"}.
        For grep: {"hits": [{"path","line_no","line"}, ...]}.
    """
    top_k = max(1, min(int(top_k), 15))

    if mode == "search":
        if not query:
            return json.dumps({"error": "search requires `query`."})
        filters: dict[str, Any] = {}
        if company:
            filters["company"] = company
        if product_area:
            filters["product_area"] = product_area
        hits = _search(
            query,
            filters=filters or None,
            top_k=top_k,
            score_threshold=score_threshold,
            rerank=rerank,
        )
        compact = [h.to_compact() for h in hits]
        _record("search", {"query": query, "filters": filters, "top_k": top_k, "rerank": rerank}, f"{len(compact)} hits")
        return json.dumps({"hits": compact}, ensure_ascii=False)

    if mode == "read":
        if not path:
            return json.dumps({"error": "read requires `path`."})
        result = _read_doc(path, max_chars=max_chars)
        summary = f"{result.get('char_count', 0)} chars" + (" (truncated)" if result.get("truncated") else "")
        _record("read", {"path": path, "max_chars": max_chars}, summary)
        return json.dumps(result, ensure_ascii=False)

    if mode == "grep":
        if not query:
            return json.dumps({"error": "grep requires `query` (the regex)."})
        # Map company -> directory scope.
        scope = None
        if company:
            scope = {"HackerRank": "hackerrank", "Claude": "claude", "Visa": "visa"}.get(company)
        hits = _grep(query, scope=scope, max_hits=min(top_k * 4, 60))
        _record("grep", {"pattern": query, "scope": scope}, f"{len(hits)} matches")
        return json.dumps({"hits": hits}, ensure_ascii=False)

    return json.dumps({"error": f"unknown mode: {mode!r}. Use 'search', 'read', or 'grep'."})
