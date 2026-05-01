"""Eval the sample run: diff support_tickets/output.csv vs sample_support_tickets.csv.

Compares status, request_type, and product_area row-by-row. Status / request_type
use case-insensitive equality. product_area is a soft string match (lowercased,
underscore/hyphen-normalized) since GT casing/slug style is not 100% consistent
and rows 2 and 10 have empty product_area in GT.

Run from repo root:
    .venv/bin/python code/runner/eval_sample.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GT = REPO / "support_tickets" / "sample_support_tickets.csv"
PRED = REPO / "support_tickets" / "output.csv"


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
    return 0


if __name__ == "__main__":
    sys.exit(main())
