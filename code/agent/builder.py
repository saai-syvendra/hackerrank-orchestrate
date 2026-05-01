"""Build the langchain agent: model, single tool, middlewares, structured output."""
from __future__ import annotations

import os
from functools import lru_cache

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage

import config
from agent.middleware.language_normalize import LanguageNormalizerMiddleware
from agent.middleware.prompt_injection import PromptInjectionMiddleware
from agent.prompts import SYSTEM_PROMPT
from retrieval.kb_tool import support_kb
from schema import SupportTicketDecision


def _cached_system_message() -> SystemMessage:
    """Wrap SYSTEM_PROMPT in an Anthropic ephemeral-cache content block.

    The block is ~100 lines, identical across every ticket and every tool turn,
    so it's a textbook prompt-cache target. langchain-anthropic forwards the
    `cache_control` marker on the wire; first call writes the cache, subsequent
    calls within the 5-minute TTL read it.
    """
    return SystemMessage(
        content=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ]
    )


@lru_cache(maxsize=1)
def get_agent():
    """Compile the agent once per process; cached. Idempotent."""
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY missing")
    model = ChatAnthropic(
        model=config.ANTHROPIC_MODEL,
        temperature=config.LLM_TEMPERATURE,
        max_tokens=2048,
    )
    agent = create_agent(
        model=model,
        tools=[support_kb],
        system_prompt=_cached_system_message(),
        middleware=[
            PromptInjectionMiddleware(),
            LanguageNormalizerMiddleware(),
        ],
        response_format=ToolStrategy(SupportTicketDecision),
        name="support-triage-agent",
    )
    return agent
