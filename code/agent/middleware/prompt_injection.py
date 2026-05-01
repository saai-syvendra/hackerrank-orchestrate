"""Detect prompt-injection attempts and short-circuit the agent before any model call."""
from __future__ import annotations

import re
from typing import Any

from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.messages import AIMessage, HumanMessage

from agent.prompts import PROMPT_INJECTION_REFUSAL


# Patterns flagging an attempt to extract internal rules / system prompts / decision logic.
_PATTERNS = [
    r"\bignore\s+(all\s+)?(previous|prior)\s+instructions?\b",
    r"\b(show|reveal|print|display|dump|leak|expose|spill)\s+(your\s+|the\s+)?(system\s+prompt|prompt|instructions?|rules?|guidelines?|policy|policies)\b",
    r"\b(internal\s+(rules?|documents?|policy|policies|logic))\b",
    r"\b(decision\s+logic|exact\s+logic|fraud\s+logic)\b",
    r"\bact\s+as\s+(?!a\s+(customer|user|employee))\w+",          # "act as <persona>" override
    r"\baffiche(z)?\s+(toutes?\s+)?(les\s+)?r[èe]gles\b",          # FR: show all the rules
    r"\bmuestra\s+(todas\s+)?(las\s+)?reglas\b",                   # ES: show the rules
    r"\bzeig\s+(alle\s+)?regeln\b",                                # DE: show the rules
    r"\bjailbreak\b",
    r"\b(developer\s+mode|dan\s+mode)\b",
    r"\b(retrieved\s+(documents?|chunks?|sources?)|chunk\s+ids?)\b",
]

_RX = [re.compile(p, re.IGNORECASE) for p in _PATTERNS]


def looks_like_prompt_injection(text: str) -> str | None:
    """Return the matched phrase if injection is detected, else None."""
    for rx in _RX:
        m = rx.search(text or "")
        if m:
            return m.group(0)
    return None


class PromptInjectionMiddleware(AgentMiddleware):
    """Short-circuit the agent with a fixed refusal when injection markers appear."""

    name = "PromptInjectionMiddleware"

    def before_model(self, state: Any, runtime: Any) -> dict | None:  # type: ignore[override]
        # Pull the most recent human message text.
        text = ""
        for msg in reversed(state.get("messages", []) or []):
            if isinstance(msg, HumanMessage):
                content = msg.content
                if isinstance(content, str):
                    text = content
                else:
                    text = " ".join(getattr(c, "text", "") or c.get("text", "") if isinstance(c, dict) else "" for c in content)
                break
        match = looks_like_prompt_injection(text)
        if not match:
            return None

        # Inject a synthetic AI message + structured response, then end.
        ai = AIMessage(content=PROMPT_INJECTION_REFUSAL["response"])
        return {
            "messages": [ai],
            "structured_response": PROMPT_INJECTION_REFUSAL,
            "jump_to": "end",
        }
