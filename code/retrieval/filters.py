"""Typed filter -> safe SQL WHERE for LanceDB.

The agent passes filters as a dict; we coerce through Pydantic for safety
and emit a parameter-free SQL string. Values are quoted with backslash-escaping.
"""
from __future__ import annotations

from schema import Filters


def _q(s: str) -> str:
    """Single-quote escape for SQL literals."""
    return "'" + s.replace("'", "''") + "'"


def filters_to_sql(filters: dict | Filters | None) -> str | None:
    if filters is None:
        return None
    f = filters if isinstance(filters, Filters) else Filters.model_validate(filters)
    parts: list[str] = []
    if f.company:
        parts.append(f"company = {_q(f.company)}")
    if f.product_area:
        if isinstance(f.product_area, list):
            quoted = ", ".join(_q(p) for p in f.product_area if p)
            if quoted:
                parts.append(f"product_area IN ({quoted})")
        else:
            parts.append(f"product_area = {_q(f.product_area)}")
    if f.breadcrumbs_contains:
        # LanceDB supports array_contains on list columns.
        parts.append(f"array_contains(breadcrumbs, {_q(f.breadcrumbs_contains)})")
    return " AND ".join(parts) if parts else None
