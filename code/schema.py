"""Pydantic schemas: agent output, retrieval hits, filters."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from config import ALLOWED_REQUEST_TYPES, ALLOWED_STATUSES


class SupportTicketDecision(BaseModel):
    """The structured output the agent must produce for each ticket."""

    status: Literal["replied", "escalated"] = Field(
        description="'replied' if the ticket can be answered safely from the corpus; "
        "'escalated' if it must go to a human (high-risk, sensitive, out-of-scope, "
        "insufficient evidence, override demand, identity theft, fraud, etc.)."
    )
    request_type: Literal["product_issue", "feature_request", "bug", "invalid"] = Field(
        description="'product_issue' = how-to / configuration / usage question; "
        "'feature_request' = asking for new capability; "
        "'bug' = something broken in production; "
        "'invalid' = pleasantry, out-of-scope, or nonsensical."
    )
    product_area: str = Field(
        description="Slugified support category (lowercase_with_underscores). "
        "Pick the closest match to the cited article's breadcrumb. "
        "Use 'general' only if no document was cited."
    )
    response: str = Field(
        description="The user-facing answer if status='replied'. "
        "If status='escalated', use a brief escalation acknowledgement. "
        "Must be grounded in the corpus when replying — never fabricate steps or policies."
    )
    justification: str = Field(
        description="Concise (1-3 sentences) explanation of the routing/answering decision. "
        "Reference the article paths or breadcrumbs that informed the decision."
    )
    cited_paths: list[str] = Field(
        default_factory=list,
        description="Relative paths under data/ for the articles that grounded the response. "
        "Empty list is allowed for pleasantries, refusals, and escalations.",
    )

    @field_validator("product_area")
    @classmethod
    def _slugify(cls, v: str) -> str:
        return v.strip().lower().replace(" ", "_").replace("-", "_") or "general"


class Hit(BaseModel):
    """One retrieval hit returned to the agent."""

    path: str
    company: str
    product_area: str
    title: str
    breadcrumbs: list[str] = Field(default_factory=list)
    source_url: str = ""
    snippet: str
    score: float
    char_start: int = 0
    char_end: int = 0

    def to_compact(self) -> dict:
        return {
            "path": self.path,
            "title": self.title,
            "product_area": self.product_area,
            "breadcrumbs": self.breadcrumbs,
            "source_url": self.source_url,
            "score": round(self.score, 4),
            "snippet": self.snippet,
        }


class Filters(BaseModel):
    """Typed filter spec the agent can pass. Translated to safe SQL-WHERE."""

    company: str | None = None
    product_area: str | list[str] | None = None
    breadcrumbs_contains: str | None = None

    @field_validator("company")
    @classmethod
    def _validate_company(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip()
        if v.lower() in ("none", "", "null"):
            return None
        # Accept HackerRank/Claude/Visa case-insensitively, normalize to canonical.
        for canon in ("HackerRank", "Claude", "Visa"):
            if v.lower() == canon.lower():
                return canon
        return None  # unknown company → drop the filter rather than error
