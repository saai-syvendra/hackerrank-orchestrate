"""Single-shot Haiku classifier for product_area on short-circuited tickets.

The pre-LLM rule layer (pleasantry / out_of_scope / too_vague /
prompt_injection) used to stamp product_area="general", throwing away
the only signal we have about where the ticket should be filed. Haiku 4.5
with the fixed slug list does this in ~80-150ms for ~$0.0001 per ticket
and is cacheable on disk by content hash.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Optional

from anthropic import Anthropic

import config
from ingest.product_area import KNOWN_LABELS

_CACHE_PATH = config.CACHE_DIR / "product_area_classifier.json"
_CACHE: Optional[dict[str, str]] = None
_CLIENT: Optional[Anthropic] = None

_SYSTEM = (
    "You classify a support ticket into ONE product_area slug from this "
    "fixed list. Reply with the slug only — lowercase, snake_case, no "
    "punctuation, no explanation, no quotes.\n\n"
    "Slugs: " + ", ".join(KNOWN_LABELS) + ".\n\n"
    "Rules:\n"
    "- Pick the slug that names the product surface the ticket came "
    "through, even if the ticket itself is off-topic, a pleasantry, "
    "or a refusal.\n"
    "- If the ticket mentions a specific product (Claude, HackerRank, "
    "Visa) or a feature, prefer the matching slug.\n"
    "- For trivia / casual chat sent to a conversational AI, prefer "
    "conversation_management over general.\n"
    "- Use 'general' only when nothing else fits."
)


def _load_cache() -> dict[str, str]:
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    if _CACHE_PATH.exists():
        try:
            _CACHE = json.loads(_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            _CACHE = {}
    else:
        _CACHE = {}
    return _CACHE


def _save_cache() -> None:
    if _CACHE is None:
        return
    _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    _CACHE_PATH.write_text(
        json.dumps(_CACHE, indent=2, sort_keys=True), encoding="utf-8"
    )


def _key(issue: str, subject: str, company: str) -> str:
    h = hashlib.sha256()
    h.update(f"{company}\n{subject}\n{issue}".encode("utf-8"))
    return h.hexdigest()[:16]


def _client() -> Anthropic:
    global _CLIENT
    if _CLIENT is None:
        # Tight timeout — a hung classifier should never block the pipeline.
        # The fallback to "general" is cheap, so we'd rather give up fast.
        _CLIENT = Anthropic(timeout=10.0, max_retries=1)
    return _CLIENT


def classify_product_area(issue: str, subject: str, company: str) -> str:
    """Return a slug from KNOWN_LABELS. Falls back to 'general' on any
    error, missing API key, or out-of-list reply."""
    if not (issue or subject):
        return "general"
    cache = _load_cache()
    k = _key(issue or "", subject or "", company or "")
    if k in cache:
        return cache[k]
    if not os.getenv("ANTHROPIC_API_KEY"):
        return "general"
    user_msg = (
        f"Company: {company or 'Unknown / cross-domain'}\n"
        f"Subject: {subject or '(none)'}\n"
        f"Issue: {issue or '(none)'}\n\nSlug:"
    )
    try:
        resp = _client().messages.create(
            model=config.ANTHROPIC_HAIKU_MODEL,
            max_tokens=20,
            temperature=0,
            system=[{
                "type": "text",
                "text": _SYSTEM,
                "cache_control": {"type": "ephemeral"},
            }],
            messages=[{"role": "user", "content": user_msg}],
        )
        slug = (
            "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
            .strip()
            .lower()
            .replace(" ", "_")
            .replace("-", "_")
        )
    except Exception:  # noqa: BLE001
        return "general"
    if slug not in KNOWN_LABELS:
        slug = "general"
    cache[k] = slug
    _save_cache()
    return slug
