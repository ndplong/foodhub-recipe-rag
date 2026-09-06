"""Resolve USDA ids from the local Qdrant ingredients collection."""

from __future__ import annotations

from typing import Iterable

_LOOKED_UP: dict[str, int | None] = {}


def qdrant_queried(query: str) -> bool:
    return str(query or "").strip().lower() in _LOOKED_UP


def lookup_ingredient_ids(queries: Iterable[str]) -> dict[str, int]:
    pending: list[str] = []
    found: dict[str, int] = {}
    for raw in queries:
        key = str(raw or "").strip().lower()
        if not key:
            continue
        if key in _LOOKED_UP:
            cached = _LOOKED_UP[key]
            if cached:
                found[key] = cached
            continue
        pending.append(key)

    unique = list(dict.fromkeys(pending))
    if not unique:
        return found

    try:
        from rag.ingredient_lookup import lookup_ingredient_hits

        hits = lookup_ingredient_hits(unique, k=1)
    except Exception:
        return found

    by_query: dict[str, int | None] = {}
    for item in hits or []:
        if not isinstance(item, dict):
            continue
        query = str(item.get("query") or "").strip().lower()
        if not query:
            continue
        try:
            mapped_id = int(item["mapped_id"])
        except (KeyError, TypeError, ValueError):
            mapped_id = None
        by_query[query] = mapped_id if mapped_id else None

    for key in unique:
        mapped_id = by_query.get(key)
        _LOOKED_UP[key] = mapped_id
        if mapped_id:
            found[key] = mapped_id
    return found


def lookup_ingredient_id(query: str) -> int | None:
    key = str(query or "").strip().lower()
    if not key:
        return None
    if key in _LOOKED_UP:
        return _LOOKED_UP[key]
    return lookup_ingredient_ids([key]).get(key)
