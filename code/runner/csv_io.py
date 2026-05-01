"""CSV reading + writing. Stable header order, single-line cells (no embedded newlines)."""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import config


_PARA_BREAK_RE = re.compile(r"\n\s*\n+")
_WS_RE = re.compile(r"[ \t\r\n]+")


def _flatten(text: str) -> str:
    """Collapse multi-line text into a single line.

    - paragraph breaks become "  " (double space) so numbered lists/sections stay scannable;
    - all remaining whitespace runs collapse to a single space.
    Keeps the cell readable as one line in any CSV consumer that doesn't handle embedded \n.
    """
    if not text:
        return ""
    s = _PARA_BREAK_RE.sub("  ", text)
    s = _WS_RE.sub(" ", s)
    return s.strip()


@dataclass
class Ticket:
    row_index: int           # 1-based, matches the human "row N" terminology
    issue: str
    subject: str
    company: str             # canonical: HackerRank | Claude | Visa | "" (None)


def _normalize_company(raw: str) -> str:
    if raw is None:
        return ""
    s = raw.strip()
    if not s or s.lower() in ("none", "null"):
        return ""
    for canon in ("HackerRank", "Claude", "Visa"):
        if s.lower() == canon.lower():
            return canon
    return s  # leave unknown values intact for visibility


def read_tickets(path: Path) -> list[Ticket]:
    out: list[Ticket] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        # Accept either "Issue/Subject/Company" or "issue/subject/company".
        for i, row in enumerate(reader, start=1):
            issue = row.get("Issue") or row.get("issue") or ""
            subject = row.get("Subject") or row.get("subject") or ""
            company = row.get("Company") or row.get("company") or ""
            if not issue.strip() and not subject.strip():
                continue
            out.append(Ticket(
                row_index=i,
                issue=issue,
                subject=subject,
                company=_normalize_company(company),
            ))
    return out


def init_output_csv(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(config.OUTPUT_HEADER), quoting=csv.QUOTE_MINIMAL)
        w.writeheader()


def append_output_row(path: Path, ticket: Ticket, decision: dict) -> None:
    row = {
        "issue": _flatten(ticket.issue),
        "subject": _flatten(ticket.subject),
        "company": ticket.company or "None",
        "response": _flatten(decision.get("response", "")),
        "product_area": decision.get("product_area", ""),
        "status": decision.get("status", ""),
        "request_type": decision.get("request_type", ""),
        "justification": _flatten(decision.get("justification", "")),
    }
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(config.OUTPUT_HEADER), quoting=csv.QUOTE_MINIMAL)
        w.writerow(row)
