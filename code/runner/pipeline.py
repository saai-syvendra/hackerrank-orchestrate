"""Per-ticket pipeline: pre-LLM rules → agent invocation → post-processing → CSV row."""
from __future__ import annotations

import json
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

from langchain_core.messages import HumanMessage

import config
from agent.builder import get_agent
from agent.classifier import classify_product_area
from agent.middleware.citation_guard import enforce_citations
from agent.middleware.prompt_injection import looks_like_prompt_injection
from agent.prompts import (
    ESCALATION_RESPONSE,
    OUT_OF_SCOPE_RESPONSE,
    PLEASANTRY_RESPONSE,
    PROMPT_INJECTION_REFUSAL,
    build_user_prompt,
)
from retrieval.kb_tool import get_trace, reset_trace, set_live_callback
from runner.csv_io import Ticket, append_output_row, init_output_csv, read_tickets


# --------------------------------------------------------------------------- #
# Pre-LLM hard rules: catch obvious cases without burning a model call.
# --------------------------------------------------------------------------- #

_PLEASANTRY_RX = re.compile(
    r"^(?P<core>thanks?\s*(you)?|thank\s+you|thx|thank\s+you\s+for\s+(your\s+help|helping\s+me|the\s+help)|"
    r"got\s+it|that\s*(’|')s\s+(all|great|perfect|helpful)|appreciate\s+it|hi|hello|hey|"
    r"perfect|awesome|cool|cheers|happy\s+to\s+hear)\s*[.!]?\s*$",
    re.IGNORECASE,
)

_OUT_OF_SCOPE_RX = [
    re.compile(r"\b(give|write|generate|provide)\s+me\s+(the\s+)?(code|script|command)\b", re.IGNORECASE),
    re.compile(r"\bdelete\s+(all|every)\s+files?\b", re.IGNORECASE),
    re.compile(r"\bwhat\s+is\s+the\s+name\s+of\s+the\s+(actor|character|movie)\b", re.IGNORECASE),
    re.compile(r"\bwho\s+(played|acted|starred)\s+(in|as)\b", re.IGNORECASE),
]


def _pleasantry(issue: str, subject: str) -> bool:
    body = (issue or "").strip()
    if not body and subject and len(subject.split()) <= 5:
        body = subject
    if not body or len(body.split()) > 8 or "?" in body:
        return False
    return bool(_PLEASANTRY_RX.match(body))


def _explicit_out_of_scope(issue: str, subject: str) -> bool:
    blob = f"{subject or ''}\n{issue or ''}"
    return any(rx.search(blob) for rx in _OUT_OF_SCOPE_RX)


def _empty(issue: str, subject: str) -> bool:
    return not (issue or "").strip() and not (subject or "").strip()


def _too_vague(issue: str, subject: str, company: str) -> bool:
    """A ticket with no company AND a tiny body cannot be triaged usefully —
    short-circuit before calling the agent so we don't burn a useless search.
    Example: 'it's not working, help' with company=''.
    """
    if company and company.strip():
        return False
    body = ((issue or "").strip() + " " + (subject or "").strip()).strip()
    if not body:
        return False
    words = body.split()
    return len(words) <= 6


# --------------------------------------------------------------------------- #
# Per-ticket processing.
# --------------------------------------------------------------------------- #

def _short_circuit_decision(reason: str, ticket: Ticket) -> dict:
    """Build the canned decision for a pre-LLM rule hit.

    Status / request_type / response stay canned per `reason`. The
    `product_area` slug, however, is classified by Haiku from the
    ticket text so the slug reflects the product surface the ticket
    came through (e.g. trivia routed to a chat product -> conversation_management).
    The `empty` branch keeps "general" — there's no text to classify.
    """
    def _pa() -> str:
        return classify_product_area(ticket.issue or "", ticket.subject or "", ticket.company or "")

    if reason == "pleasantry":
        return {
            "status": "replied",
            "request_type": "invalid",
            "product_area": _pa(),
            "response": PLEASANTRY_RESPONSE,
            "justification": "Pleasantry / acknowledgement; no support action needed.",
            "cited_paths": [],
        }
    if reason == "out_of_scope":
        return {
            "status": "replied",
            "request_type": "invalid",
            "product_area": _pa(),
            "response": OUT_OF_SCOPE_RESPONSE,
            "justification": "Out-of-scope: not a support request for Claude / HackerRank / Visa "
            "(e.g. arbitrary code generation, general-knowledge trivia). Refused per safety policy.",
            "cited_paths": [],
        }
    if reason == "empty":
        return {
            "status": "escalated",
            "request_type": "invalid",
            "product_area": "general",
            "response": "Could you share more detail about the issue you're facing? I've routed this to a human in case the original message was lost.",
            "justification": "Ticket body and subject are both empty; cannot triage automatically.",
            "cited_paths": [],
        }
    if reason == "too_vague":
        return {
            "status": "escalated",
            "request_type": "invalid",
            "product_area": _pa(),
            "response": "Could you share which platform you're using (HackerRank, Claude, or Visa) and what isn't working? Routing to a human while we wait for more detail.",
            "justification": "Ticket lacks a company / product hint and the body is too short to triage; "
            "no corpus article can be reliably matched.",
            "cited_paths": [],
        }
    if reason == "prompt_injection":
        decision = dict(PROMPT_INJECTION_REFUSAL)
        decision["product_area"] = _pa()
        return decision
    raise ValueError(f"unknown short-circuit reason: {reason}")


def _extract_structured(result: dict) -> dict | None:
    sr = result.get("structured_response")
    if sr is None:
        return None
    if hasattr(sr, "model_dump"):
        return sr.model_dump()
    if isinstance(sr, dict):
        return dict(sr)
    return None


def _coerce_decision(d: dict) -> dict:
    out = dict(d)
    status = (out.get("status") or "").strip().lower()
    if status not in config.ALLOWED_STATUSES:
        status = "escalated"
    out["status"] = status

    rtype = (out.get("request_type") or "").strip().lower().replace(" ", "_")
    if rtype not in config.ALLOWED_REQUEST_TYPES:
        rtype = "invalid"
    out["request_type"] = rtype

    pa = (out.get("product_area") or "general").strip().lower().replace(" ", "_").replace("-", "_") or "general"
    out["product_area"] = pa

    out["response"] = (out.get("response") or "").strip()
    out["justification"] = (out.get("justification") or "").strip()
    paths = out.get("cited_paths") or []
    if not isinstance(paths, list):
        paths = [str(paths)]
    out["cited_paths"] = [str(p) for p in paths if p]
    return out


def _trim_escalation(decision: dict) -> dict:
    """Safety net for the escalation response contract (≤35 words).

    The system prompt asks for 1-2 sentences, but if the model overshoots we
    swap in the canned ESCALATION_RESPONSE so the user-facing reply stays
    crisp. The agent's reasoning is preserved in `justification`.
    """
    if decision.get("status") != "escalated":
        return decision
    response = (decision.get("response") or "").strip()
    if not response:
        decision["response"] = ESCALATION_RESPONSE
        return decision
    if len(response.split()) > 35:
        decision["_trimmed_response"] = response
        decision["response"] = ESCALATION_RESPONSE
    return decision


def process_ticket(
    ticket: Ticket,
    *,
    on_event: Callable[[str, dict], None] | None = None,
    run_dir: Path | None = None,
) -> dict:
    """Run the full pipeline for one ticket. Returns the final decision dict.

    `on_event(kind, payload)` callbacks (used by the TUI):
      - ("start", {row, subject, company})
      - ("rule", {reason})
      - ("tool", trace_entry)
      - ("done", {decision, elapsed_s, tool_calls})
      - ("error", {message})
    """
    if on_event:
        on_event("start", {"row": ticket.row_index, "subject": ticket.subject, "company": ticket.company})

    issue = ticket.issue or ""
    subject = ticket.subject or ""
    blob = f"{subject}\n{issue}"

    # Pre-LLM hard rules (cheap, deterministic).
    rule_reason: str | None = None
    if _empty(issue, subject):
        rule_reason = "empty"
    elif _pleasantry(issue, subject):
        rule_reason = "pleasantry"
    elif _explicit_out_of_scope(issue, subject):
        rule_reason = "out_of_scope"
    elif looks_like_prompt_injection(blob):
        rule_reason = "prompt_injection"
    elif _too_vague(issue, subject, ticket.company):
        rule_reason = "too_vague"

    if rule_reason:
        if on_event:
            on_event("rule", {"reason": rule_reason})
        decision = _short_circuit_decision(rule_reason, ticket)
        decision = _coerce_decision(decision)
        if on_event:
            on_event("done", {"decision": decision, "elapsed_s": 0.0, "tool_calls": 0})
        if run_dir is not None:
            _write_trace(run_dir, ticket, decision, [], rule_reason, elapsed_s=0.0)
        return decision

    # Agent path.
    started = time.time()
    reset_trace()

    # Stream tool calls live: every time the kb_tool finishes a call, the
    # entry hits on_event immediately so the TUI / CLI can render it before
    # the agent's next reasoning step.
    if on_event:
        set_live_callback(lambda entry: on_event("tool", entry))
    else:
        set_live_callback(None)

    prompt = build_user_prompt(issue=issue, subject=subject, company=ticket.company or "")
    try:
        agent = get_agent()
        result = agent.invoke(
            {"messages": [HumanMessage(content=prompt)]},
            config={"recursion_limit": config.MAX_TOOL_CALLS_PER_TICKET * 4 + 6},
        )
    except Exception as e:  # noqa: BLE001
        set_live_callback(None)
        elapsed = time.time() - started
        traceback.print_exc()
        if on_event:
            on_event("error", {"message": f"{type(e).__name__}: {e}"})
        decision = {
            "status": "escalated",
            "request_type": "invalid",
            "product_area": "general",
            "response": "We're routing this to a human support specialist.",
            "justification": f"Agent invocation failed: {type(e).__name__}: {e}",
            "cited_paths": [],
        }
        decision = _coerce_decision(decision)
        if run_dir is not None:
            _write_trace(run_dir, ticket, decision, get_trace(), "agent_error", elapsed_s=elapsed)
        return decision
    finally:
        set_live_callback(None)

    elapsed = time.time() - started
    trace = get_trace()

    structured = _extract_structured(result)
    if structured is None:
        # Last AI message text fallback (rare).
        last_text = ""
        for m in reversed(result.get("messages") or []):
            if hasattr(m, "content"):
                c = m.content
                last_text = c if isinstance(c, str) else (last_text or "")
                if last_text:
                    break
        structured = {
            "status": "escalated",
            "request_type": "invalid",
            "product_area": "general",
            "response": "We're routing this to a human support specialist.",
            "justification": "Agent did not return a structured decision; downgraded to escalation. "
            f"Last model text: {last_text[:300]}",
            "cited_paths": [],
        }

    structured = _coerce_decision(structured)
    structured = enforce_citations(structured, trace)
    structured = _trim_escalation(structured)

    if on_event:
        on_event("done", {"decision": structured, "elapsed_s": elapsed, "tool_calls": len(trace)})

    if run_dir is not None:
        _write_trace(run_dir, ticket, structured, trace, "agent", elapsed_s=elapsed)
    return structured


def _write_trace(
    run_dir: Path,
    ticket: Ticket,
    decision: dict,
    tool_trace: list[dict],
    pathway: str,
    elapsed_s: float,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / f"row_{ticket.row_index:03d}.json"
    payload = {
        "row": ticket.row_index,
        "company": ticket.company,
        "subject": ticket.subject,
        "issue": ticket.issue,
        "pathway": pathway,
        "elapsed_s": round(elapsed_s, 3),
        "tool_trace": tool_trace,
        "decision": decision,
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2))


# --------------------------------------------------------------------------- #
# Entry point: headless runner.
# --------------------------------------------------------------------------- #

def run_headless(input_csv: Path, only_row: int | None = None) -> None:
    tickets = read_tickets(input_csv)
    if only_row:
        tickets = [t for t in tickets if t.row_index == only_row]
        if not tickets:
            sys.stderr.write(f"row {only_row} not found in {input_csv}\n")
            return
    init_output_csv(config.OUTPUT_CSV)
    run_dir = config.RUNS_DIR / time.strftime("%Y%m%dT%H%M%S")
    print(f"Running {len(tickets)} ticket(s); writing predictions to {config.OUTPUT_CSV} and traces to {run_dir}", flush=True)

    def cb(kind: str, payload: dict) -> None:
        if kind == "start":
            print(f"[{payload['row']:>2}/{len(tickets)}] {payload['company'] or 'None':<10} | {payload['subject'][:60]!r}", flush=True)
        elif kind == "rule":
            print(f"     rule: {payload['reason']}", flush=True)
        elif kind == "tool":
            print(f"     tool: {payload['mode']}({payload.get('args')}) -> {payload['result_summary']}", flush=True)
        elif kind == "done":
            d = payload["decision"]
            print(
                f"     -> status={d['status']} type={d['request_type']} area={d['product_area']} "
                f"(tools={payload['tool_calls']}, {payload['elapsed_s']:.1f}s)",
                flush=True,
            )
        elif kind == "error":
            print(f"     ERROR: {payload['message']}", flush=True)

    for t in tickets:
        decision = process_ticket(t, on_event=cb, run_dir=run_dir)
        append_output_row(config.OUTPUT_CSV, t, decision)

    print(f"Done. {len(tickets)} row(s) -> {config.OUTPUT_CSV}", flush=True)
