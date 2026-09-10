"""Reuse mapped_ingredients when ingredient lines match recipes.csv exactly.

O(1) in-memory lookup after one CSV load. Qdrant is not used: no exact-list
index, and a Tailscale scroll is slower than a local hash map.
"""

from __future__ import annotations

import ast
import csv
import json
import logging
from functools import lru_cache
from typing import Any, Optional

from config import RECIPES_CSV

logger = logging.getLogger(__name__)

csv.field_size_limit(10**7)


def normalize_ingredient_lines(lines: list[Any] | None) -> tuple[str, ...]:
    return tuple(str(line).strip() for line in (lines or []) if str(line).strip())


def _parse_list(value: Any) -> list:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return value
    text = str(value)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return []
    return parsed if isinstance(parsed, list) else []


def _mapped_from_payload(raw: Any) -> list[dict[str, Any]]:
    items = raw if isinstance(raw, list) else _parse_list(raw)
    return [item for item in items if isinstance(item, dict) and item.get("mapped_id") is not None]


def _servings_from(raw: Any) -> Optional[int]:
    try:
        value = int(float(raw or 0))
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


@lru_cache(maxsize=1)
def _csv_mapping_index() -> dict[tuple[str, ...], dict[str, Any]]:
    path = RECIPES_CSV
    index: dict[tuple[str, ...], dict[str, Any]] = {}
    if not path.is_file():
        logger.warning("recipes.csv not found at %s", path)
        return index
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = normalize_ingredient_lines(_parse_list(row.get("ingredients")))
            mapped = _mapped_from_payload(row.get("mapped_ingredients"))
            if not key or not mapped or key in index:
                continue
            index[key] = {
                "ner": [str(item).strip() for item in _parse_list(row.get("ner")) if str(item).strip()],
                "mapped_ingredients": mapped,
                "estimated_servings": _servings_from(row.get("estimated_servings")),
                "source": "recipes.csv",
                "source_id": row.get("id"),
            }
    logger.info("Loaded %s exact ingredient-list mappings from %s", len(index), path)
    return index


def find_reused_mapping(lines: list[str]) -> Optional[dict[str, Any]]:
    """Return recipes.csv mapped_ingredients when ingredient lines match exactly."""
    key = normalize_ingredient_lines(lines)
    if not key:
        return None
    hit = _csv_mapping_index().get(key)
    if not hit:
        return None
    return {
        "ner": list(hit.get("ner") or []),
        "mapped_ingredients": [dict(item) for item in hit["mapped_ingredients"]],
        "estimated_servings": hit.get("estimated_servings"),
        "source": hit.get("source"),
        "source_id": hit.get("source_id"),
    }
