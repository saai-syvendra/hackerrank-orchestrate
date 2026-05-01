"""Sandboxed reader for the corpus. Read-only by design.

Only paths under data/ resolve; symlink/.. traversal is rejected.
"""
from __future__ import annotations

import re
from pathlib import Path

import config


def _resolve_safe(rel_or_abs: str) -> Path | None:
    """Return absolute path if it resolves under data/; else None."""
    raw = rel_or_abs.strip()
    if not raw:
        return None
    p = Path(raw)
    if not p.is_absolute():
        # Allow either 'data/...' or just the segment after data/ (e.g. 'visa/support.md')
        if p.parts and p.parts[0] == "data":
            p = config.REPO_ROOT / p
        else:
            p = config.DATA_DIR / p
    p = p.resolve()
    try:
        p.relative_to(config.DATA_DIR.resolve())
    except ValueError:
        return None
    if not p.exists() or not p.is_file():
        return None
    return p


def read_doc(path: str, max_chars: int = 8000) -> dict:
    """Read a markdown doc from data/. Returns {path, title, body, truncated}."""
    p = _resolve_safe(path)
    if p is None:
        return {"error": f"path not found or outside data/: {path!r}", "path": path}
    try:
        text = p.read_text(encoding="utf-8")
    except Exception as e:
        return {"error": f"failed to read {path}: {e}", "path": path}
    truncated = False
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n[...truncated]"
        truncated = True
    return {
        "path": str(p.relative_to(config.REPO_ROOT)),
        "body": text,
        "truncated": truncated,
        "char_count": len(text),
    }


def grep(pattern: str, *, max_hits: int = 30, ignore_case: bool = True, scope: str | None = None) -> list[dict]:
    """Literal regex grep across data/. Returns up to max_hits {path, line_no, line}.

    `scope` may be a relative subdirectory (e.g. 'visa', 'hackerrank/screen').
    """
    flags = re.IGNORECASE if ignore_case else 0
    try:
        rx = re.compile(pattern, flags)
    except re.error as e:
        return [{"error": f"invalid regex: {e}"}]
    base = config.DATA_DIR / scope if scope else config.DATA_DIR
    base = base.resolve()
    try:
        base.relative_to(config.DATA_DIR.resolve())
    except ValueError:
        return [{"error": f"scope outside data/: {scope!r}"}]
    if not base.exists():
        return [{"error": f"scope does not exist: {scope!r}"}]

    hits: list[dict] = []
    for md in sorted(base.rglob("*.md")):
        try:
            text = md.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for i, line in enumerate(text.splitlines(), start=1):
            if rx.search(line):
                hits.append({
                    "path": str(md.relative_to(config.REPO_ROOT)),
                    "line_no": i,
                    "line": line.strip()[:300],
                })
                if len(hits) >= max_hits:
                    return hits
    return hits
