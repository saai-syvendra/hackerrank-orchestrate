"""Eval the sample run: diff support_tickets/output.csv vs sample_support_tickets.csv.

Compares status, request_type, and product_area row-by-row. Status / request_type
use case-insensitive equality. product_area is a soft string match (lowercased,
underscore/hyphen-normalized) since GT casing/slug style is not 100% consistent
and rows 2 and 10 have empty product_area in GT.

Phase L.6 also reports two diagnostics that don't affect scoring:
  - response word counts (flag escalations >30 w, replies >200 w)
  - cited_paths vs read_paths from the most recent run trace dir
    (flag any cited path that the agent never actually read)

Run from repo root:
    .venv/bin/python code/runner/eval_sample.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GT = REPO / "support_tickets" / "sample_support_tickets.csv"
PRED = REPO / "support_tickets" / "output.csv"
RUNS_DIR = REPO / "support_tickets" / "runs"


def _norm(s: str) -> str:
    return (s or "").strip().lower().replace(" ", "_").replace("-", "_")


def main() -> int:
    if not GT.exists():
        sys.stderr.write(f"missing GT: {GT}\n")
        return 2
    if not PRED.exists():
        sys.stderr.write(f"missing predictions: {PRED}\n")
        return 2

    gt = list(csv.DictReader(GT.open("r", encoding="utf-8")))
    pr = list(csv.DictReader(PRED.open("r", encoding="utf-8")))

    n = min(len(gt), len(pr))
    if len(gt) != len(pr):
        print(f"WARN: row count mismatch (gt={len(gt)} pred={len(pr)}); comparing first {n}\n")

    header = "{:>2} {:<38} {:<12} {:<12} {:<14} {:<14} {:<14} {:<14}".format(
        "#", "subject", "gt_status", "pr_status", "gt_type", "pr_type", "gt_area", "pr_area"
    )
    print(header)
    print("-" * len(header))

    ok_status = ok_type = ok_area = 0
    area_strict_total = 0
    for i, (g, p) in enumerate(zip(gt[:n], pr[:n]), 1):
        s_g = _norm(g.get("Status") or "")
        s_p = _norm(p.get("status") or "")
        t_g = _norm(g.get("Request Type") or "")
        t_p = _norm(p.get("request_type") or "")
        a_g = _norm(g.get("Product Area") or "")
        a_p = _norm(p.get("product_area") or "")

        status_ok = s_g == s_p
        type_ok = t_g == t_p
        # Skip area when GT is empty.
        area_ok = (not a_g) or (a_g == a_p)
        if a_g:
            area_strict_total += 1
            if a_g == a_p:
                ok_area += 1
        if status_ok:
            ok_status += 1
        if type_ok:
            ok_type += 1

        subj = (g.get("Subject") or g.get("Issue") or "")[:36].replace("\n", " ")
        print("{:>2} {:<38} {:<12} {:<12} {:<14} {:<14} {:<14} {:<14}".format(
            i, subj,
            s_g, s_p + (" OK" if status_ok else " X"),
            t_g, t_p + (" OK" if type_ok else " X"),
            a_g or "(empty)",
            a_p + (" OK" if area_ok else " X"),
        ))

    print()
    print(f"STATUS:        {ok_status}/{n}")
    print(f"REQUEST_TYPE:  {ok_type}/{n}")
    print(f"PRODUCT_AREA:  {ok_area}/{area_strict_total} (strict, non-empty GT only)")

    # ---- L.6 diagnostics: response length + citation/read consistency ----
    print()
    print("--- response length flags ---")
    long_esc, long_rep = [], []
    for i, p in enumerate(pr[:n], 1):
        wc = len((p.get("response") or "").split())
        st = (p.get("status") or "").lower()
        if st == "escalated" and wc > 30:
            long_esc.append((i, wc))
        if st == "replied" and wc > 200:
            long_rep.append((i, wc))
    if long_esc:
        for i, wc in long_esc:
            print(f"  row {i:>2}: escalated response is {wc} words (>30)")
    if long_rep:
        for i, wc in long_rep:
            print(f"  row {i:>2}: replied response is {wc} words (>200)")
    if not long_esc and not long_rep:
        print("  none")

    print()
    print("--- citation vs read consistency (latest run dir) ---")
    latest = _latest_run_dir()
    if latest is None:
        print("  no runs dir found; skipping")
    else:
        print(f"  scanning {latest.relative_to(REPO)}")
        violations = _check_citation_consistency(latest)
        if not violations:
            print("  none")
        else:
            for row, dropped, mismatch, escalated_by_guard in violations:
                tags = []
                if dropped:
                    tags.append(f"dropped={dropped}")
                if mismatch:
                    tags.append("citation_mismatch")
                if escalated_by_guard:
                    tags.append("guard_escalated")
                print(f"  row {row:>2}: " + ", ".join(tags))
    return 0


def _latest_run_dir() -> Path | None:
    if not RUNS_DIR.exists():
        return None
    candidates = [p for p in RUNS_DIR.iterdir() if p.is_dir() and not p.name.startswith("tui_")]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _check_citation_consistency(run_dir: Path) -> list[tuple[int, list[str], bool, bool]]:
    """Return (row, dropped_paths, citation_mismatch, escalated_by_guard) for any anomalies."""
    out = []
    for path in sorted(run_dir.glob("row_*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        decision = payload.get("decision") or {}
        dropped = decision.get("_dropped_citations") or []
        mismatch = bool(decision.get("_citation_mismatch"))
        guard_escalated = bool(decision.get("justification", "").startswith("Downgraded to escalation"))
        if dropped or mismatch or guard_escalated:
            out.append((payload.get("row", 0), list(dropped), mismatch, guard_escalated))
    return out


if __name__ == "__main__":
    sys.exit(main())
