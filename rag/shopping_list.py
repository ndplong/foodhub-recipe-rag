"""Group shopping lists by USDA aisle; LLM only merges same-aisle lines."""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_AISLE = "Other"
_SLUG_NOISE = re.compile(r"[^a-z0-9]+")
_MAX_UNIQUE_LINES_PER_ITEM = 3


def _clean_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _coerce_aisle(value: Any) -> str:
    raw = str(value or "").strip()
    return raw or DEFAULT_AISLE


def _aisle_slug(aisle: str) -> str:
    slug = _SLUG_NOISE.sub("-", _coerce_aisle(aisle).casefold()).strip("-")
    return slug or "other"


def _align_aisles(count: int, keys: list | None) -> list[str]:
    aligned = [_coerce_aisle(key) for key in (keys or [])]
    if len(aligned) < count:
        aligned.extend([DEFAULT_AISLE] * (count - len(aligned)))
    return aligned[:count]


def _recipe_aisles(recipe: dict[str, Any], count: int) -> list[str]:
    # FoodHub_API sends USDA foodCategory names in `aisles`.
    # Older clients sent supermarket keys in `aisle_keys`.
    return _align_aisles(count, recipe.get("aisles") or recipe.get("aisle_keys"))


def _index_lines(recipes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    indexed: list[dict[str, Any]] = []
    for recipe in recipes:
        try:
            recipe_id = int(recipe["recipe_id"])
        except (KeyError, TypeError, ValueError):
            continue
        title = str(recipe.get("title") or f"Recipe {recipe_id}")
        planned = float(recipe.get("planned_servings") or 1)
        estimated = recipe.get("estimated_servings")
        lines = [_clean_text(line) for line in (recipe.get("ingredients") or []) if _clean_text(line)]
        aisles = _recipe_aisles(recipe, len(lines))
        for line, aisle in zip(lines, aisles):
            indexed.append(
                {
                    "index": len(indexed),
                    "recipe_id": recipe_id,
                    "recipe_title": title,
                    "planned_servings": planned,
                    "estimated_servings": estimated,
                    "line": line,
                    "aisle": aisle,
                    "aisle_key": _aisle_slug(aisle),
                }
            )
    return indexed


def _source(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "recipe_id": row["recipe_id"],
        "recipe_title": row["recipe_title"],
        "servings": row["planned_servings"],
        "line": row["line"],
    }


def _passthrough_item(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "key": f"{row['aisle_key']}-{row['index']}",
        "name": row["line"],
        "quantity_text": "",
        "sources": [_source(row)],
    }


def _format_merge_lines(lines: list[dict[str, Any]]) -> str:
    blocks = []
    for row in lines:
        extra = f"from recipe_id={row['recipe_id']}, planned {row['planned_servings']} servings"
        if row.get("estimated_servings"):
            extra += f", recipe yields {row['estimated_servings']}"
        blocks.append(f"[{row['index']}] {row['line']}  ({extra})")
    return "\n".join(blocks)


def _merge_accepted(indexes: list[int], by_index: dict[int, dict[str, Any]], name: str) -> bool:
    """Drop LLM groups that dumped a whole recipe/aisle into one row."""
    if not indexes:
        return False
    unique_lines = {by_index[index]["line"].casefold() for index in indexes}
    if len(unique_lines) > _MAX_UNIQUE_LINES_PER_ITEM:
        return False
    titles = {by_index[index]["recipe_title"].casefold() for index in indexes}
    lowered = name.casefold()
    if lowered in titles:
        return False
    if "serving" in lowered:
        return False
    return True


def _merge_aisle(lines: list[dict[str, Any]], language: str) -> list[dict[str, Any]]:
    if not lines:
        return []
    if len(lines) == 1:
        return [_passthrough_item(lines[0])]

    by_index = {int(row["index"]): row for row in lines}
    allowed = set(by_index)
    try:
        from rag.components.models import small_llm
        from rag.components.prompts import aisle_merge_prompt
        from rag.components.state import AisleMergeResult

        chain = aisle_merge_prompt | small_llm.with_structured_output(AisleMergeResult)
        result: AisleMergeResult = chain.invoke(
            {
                "language": language,
                "lines_str": _format_merge_lines(lines),
            }
        )
    except Exception:
        logger.exception("LLM same-aisle merge failed")
        return [_passthrough_item(row) for row in lines]

    items: list[dict[str, Any]] = []
    used: set[int] = set()
    for item in result.items or []:
        indexes: list[int] = []
        for raw in item.source_indexes or []:
            try:
                index = int(raw)
            except (TypeError, ValueError):
                continue
            if index in allowed and index not in used:
                indexes.append(index)
        if not indexes:
            continue
        name = _clean_text(item.name) or by_index[indexes[0]]["line"]
        if not _merge_accepted(indexes, by_index, name):
            continue
        used.update(indexes)
        sources = [_source(by_index[index]) for index in indexes]
        items.append(
            {
                "key": f"{by_index[indexes[0]]['aisle_key']}-{indexes[0]}",
                "name": name,
                "quantity_text": _clean_text(item.quantity_text),
                "sources": sources,
            }
        )

    for row in lines:
        if row["index"] not in used:
            items.append(_passthrough_item(row))
    return items


def group_shopping_list(payload: dict[str, Any]) -> dict[str, Any]:
    recipes = [row for row in (payload.get("recipes") or []) if isinstance(row, dict)]
    language = str(payload.get("language") or "en").strip() or "en"
    indexed = _index_lines(recipes)
    if not indexed:
        return {"groups": []}

    buckets: dict[str, list[dict[str, Any]]] = {}
    labels: dict[str, str] = {}
    for row in indexed:
        key = row["aisle_key"]
        buckets.setdefault(key, []).append(row)
        labels.setdefault(key, row["aisle"])

    groups = []
    for aisle_key, lines in buckets.items():
        groups.append(
            {
                "aisle_key": aisle_key,
                "aisle": labels[aisle_key],
                "items": _merge_aisle(lines, language),
            }
        )
    return {"groups": groups}
