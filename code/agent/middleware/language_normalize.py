"""Detect non-English tickets and add a translation hint for the model.

Sonnet 4.6 is fluent in major languages, but the corpus is English-only, so we
nudge the model to issue English queries to support_kb regardless of the
ticket language. We also flag the detected language for later auditing.
"""
from __future__ import annotations

from typing import Any

from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.messages import HumanMessage, SystemMessage

try:
    from langdetect import DetectorFactory, detect
    DetectorFactory.seed = 0  # deterministic
    _HAVE_LANGDETECT = True
except Exception:  # pragma: no cover
    _HAVE_LANGDETECT = False


def detect_language(text: str) -> str:
    if not _HAVE_LANGDETECT or len(text) < 12:
        return "en"
    try:
        return detect(text)
    except Exception:
        return "en"


class LanguageNormalizerMiddleware(AgentMiddleware):
    """Insert a short system note when the latest user message is non-English."""

    name = "LanguageNormalizerMiddleware"

    def before_model(self, state: Any, runtime: Any) -> dict | None:  # type: ignore[override]
        msgs = state.get("messages", []) or []
        last_human = None
        for m in reversed(msgs):
            if isinstance(m, HumanMessage):
                last_human = m
                break
        if last_human is None:
            return None
        text = last_human.content if isinstance(last_human.content, str) else ""
        lang = detect_language(text)
        if lang == "en":
            return None
        # Avoid injecting the same note twice if before_model fires multiple times.
        for m in msgs:
            if isinstance(m, SystemMessage) and "Detected ticket language" in (m.content if isinstance(m.content, str) else ""):
                return None
        note = SystemMessage(
            content=(
                f"Detected ticket language: {lang}. "
                "The support corpus is English. Always issue English queries when calling "
                "support_kb. You may write your final response in the user's language if it "
                "improves clarity, but cite English article paths in cited_paths."
            )
        )
        return {"messages": [note]}
