"""Post-hoc citation check. Run by the pipeline AFTER the agent returns.

Strict rule (Phase L.1): a path may only appear in `cited_paths` if the agent
opened it via `support_kb(mode="read", path=...)` during this turn. Citations
based on search snippets alone are dropped because the agent has not actually
verified the article body.
"""
from __future__ import annotations

from typing import Any

from agent.prompts import ESCALATION_RESPONSE


def enforce_citations(decision: dict[str, Any], tool_trace: list[dict]) -> dict[str, Any]:
    """Enforce that every cited_path was actually read.

    - If `request_type == "invalid"`: exempt (pleasantries / refusals).
    - If `status != "replied"`: exempt (escalations may have empty cited_paths
      but we still drop unread paths so the trace is honest).
    - Otherwise: filter `cited_paths` to those present in any `read` arg.
        - If anything was dropped, attach `_dropped_citations` for the trace JSON.
        - If `cited_paths` is now empty AND no `read` ever ran, downgrade to
          escalation (the model replied without any verified grounding).
        - If `cited_paths` is empty but some `read` did run, keep the reply but
          attach a `_citation_mismatch` flag — the body content was retrieved
          but the model named the wrong path.
    """
    decision = dict(decision)
    request_type = decision.get("request_type")
    status = decision.get("status")

    read_paths = {
        e.get("args", {}).get("path")
        for e in tool_trace
        if e.get("mode") == "read" and e.get("args", {}).get("path")
    }

    cited = list(decision.get("cited_paths") or [])
    kept = [p for p in cited if p in read_paths]
    dropped = [p for p in cited if p not in read_paths]

    # Always strip dropped citations from what the user/CSV sees.
    if dropped:
        decision["cited_paths"] = kept
        decision["_dropped_citations"] = dropped

    if request_type == "invalid":
        return decision
    # For escalations, dropping unread paths is enough; no further downgrade.
    if status != "replied":
        return decision

    if kept:
        return decision

    # Replied with no verified citations.
    if read_paths:
        # Model retrieved evidence but cited the wrong paths. Keep the reply
        # but record the mismatch so we can review it.
        decision["_citation_mismatch"] = True
        return decision

    # Replied without ever reading anything. Not safe — downgrade.
    decision["status"] = "escalated"
    decision["response"] = ESCALATION_RESPONSE
    decision["justification"] = (
        "Downgraded to escalation: the model replied without reading any "
        "supporting article from the corpus. Original justification: "
        + (decision.get("justification", "") or "(none)")
    )
    return decision
