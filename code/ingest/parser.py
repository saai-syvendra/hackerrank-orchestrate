"""Parse markdown docs in data/{hackerrank,claude,visa}/ into normalized records.

Three frontmatter dialects exist (see plan):
- HackerRank: title, title_slug, source_url, article_slug, last_updated_exact, breadcrumbs[]
- Claude:     title, title_slug, source_url, article_id, last_updated_iso, breadcrumbs[]
- Visa:       title, source_url, final_url, last_modified  (NO breadcrumbs)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import frontmatter

import config
from ingest.product_area import derive_product_area


@dataclass
class Document:
    """A parsed support article."""

    path: str                     # repo-relative path (e.g. "data/visa/support.md")
    abs_path: Path
    company: str                  # canonical: HackerRank | Claude | Visa
    product_area: str             # slug (lower_snake)
    title: str
    breadcrumbs: list[str] = field(default_factory=list)
    source_url: str = ""
    last_updated: str = ""        # ISO string, best effort
    body: str = ""
    is_redirect: bool = False     # short stub doc that just links elsewhere


def _company_for(abs_path: Path) -> str:
    rel = abs_path.relative_to(config.DATA_DIR)
    top = rel.parts[0]
    return {"hackerrank": "HackerRank", "claude": "Claude", "visa": "Visa"}.get(top, top)


def _last_updated(meta: dict) -> str:
    # Try the various fields in priority order.
    for key in ("last_updated_iso", "last_updated_exact", "last_modified", "last_updated"):
        v = meta.get(key)
        if v:
            return str(v)
    return ""


def _is_redirect_doc(body: str) -> bool:
    """Stub docs that just say 'this guide moved to ...' — small body and ≥1 outbound link."""
    if len(body) > 800:
        return False
    moved_phrases = ("has moved", "has been moved", "moved to", "redirected to", "view the guide", "view the submission guide")
    body_l = body.lower()
    return any(p in body_l for p in moved_phrases)


def _is_index_doc(rel_path: str) -> bool:
    return rel_path.endswith("/index.md") or rel_path == "data/" + Path(rel_path).name and Path(rel_path).name == "index.md"


def parse_doc(abs_path: Path) -> Document | None:
    """Parse one markdown file. Returns None for skip (e.g. index.md listings)."""
    rel = str(abs_path.relative_to(config.REPO_ROOT))

    # Skip the auto-generated index.md listings — they are just link directories.
    if abs_path.name == "index.md" and abs_path.parent == config.DATA_DIR / abs_path.relative_to(config.DATA_DIR).parts[0]:
        # data/<company>/index.md — skip
        return None
    if abs_path.name == "index.md":
        return None  # nested index.md — also a directory listing

    try:
        post = frontmatter.load(str(abs_path))
    except Exception:
        return None

    meta = dict(post.metadata or {})
    body = (post.content or "").strip()
    if not body:
        return None

    company = _company_for(abs_path)
    breadcrumbs = meta.get("breadcrumbs") or []
    if not isinstance(breadcrumbs, list):
        breadcrumbs = [str(breadcrumbs)]
    breadcrumbs = [str(b) for b in breadcrumbs]

    title = str(meta.get("title") or abs_path.stem)
    source_url = str(meta.get("source_url") or meta.get("final_url") or "")
    last_updated = _last_updated(meta)
    product_area = derive_product_area(company, breadcrumbs, abs_path)

    return Document(
        path=rel,
        abs_path=abs_path,
        company=company,
        product_area=product_area,
        title=title,
        breadcrumbs=breadcrumbs,
        source_url=source_url,
        last_updated=last_updated,
        body=body,
        is_redirect=_is_redirect_doc(body),
    )


def iter_docs() -> Iterator[Document]:
    """Walk all *.md under data/{hackerrank,claude,visa}/ and yield parsed Documents."""
    for company_dir in (config.DATA_DIR / "hackerrank", config.DATA_DIR / "claude", config.DATA_DIR / "visa"):
        if not company_dir.exists():
            continue
        for md in sorted(company_dir.rglob("*.md")):
            doc = parse_doc(md)
            if doc is not None:
                yield doc
