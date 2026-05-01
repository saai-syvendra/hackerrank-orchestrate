"""Post-hoc citation check. Run by the pipeline AFTER the agent returns."""
from __future__ import annotations

from typing import Any

from agent.prompts import ESCALATION_RESPONSE


def enforce_citations(decision: dict[str, Any], tool_trace: list[dict]) -> dict[str, Any]:
    """If the agent says 'replied' but never cited a corpus path, downgrade to 'escalated'.

    This is intentionally lenient: pleasantries and refusals (`request_type=='invalid'`)
    are exempt because they correctly have no citations.
    """
    decision = dict(decision)
    status = decision.get("status")
    request_type = decision.get("request_type")
    cited = decision.get("cited_paths") or []

    # Exempt categories that legitimately have no citations.
    if request_type == "invalid":
        return decision
    if status != "replied":
        return decision
    if cited:
        return decision

    # Did any search/read tool call produce a path we could have cited?
    saw_a_hit = any(
        e.get("mode") in ("search", "read", "grep") and ("hits" in (e.get("result_summary", "") or "") or "chars" in (e.get("result_summary", "") or ""))
        for e in tool_trace
    )
    if saw_a_hit:
        # Model retrieved evidence but forgot to attach it. Don't punish — keep the reply but
        # leave cited_paths empty as a signal.
        return decision

    # Replied with no retrieval AND no citation -> not safe, downgrade to escalation.
    decision["status"] = "escalated"
    decision["response"] = ESCALATION_RESPONSE
    decision["justification"] = (
        "Downgraded to escalation: the model attempted to reply without retrieving any "
        "supporting article from the corpus. Original justification: "
        + (decision.get("justification", "") or "(none)")
    )
    return decision
