"""Assign recipe aisles once; shopping-list LLM only merges same-aisle lines."""

from __future__ import annotations

import logging
from typing import Any

from rag.components.models import small_llm
from rag.components.prompts import aisle_merge_prompt, assign_aisles_prompt
from rag.components.state import AisleMergeResult, RecipeAisleAssignment

logger = logging.getLogger(__name__)

AISLE_KEYS = (
    "produce",
    "meat",
    "seafood",
    "dairy",
    "bakery",
    "pantry",
    "spices",
    "frozen",
    "other",
)

_AISLE_LABELS = {
    "en": {
        "produce": "Produce",
        "meat": "Meat",
        "seafood": "Seafood",
        "dairy": "Dairy & eggs",
        "bakery": "Bakery",
        "pantry": "Pantry",
        "spices": "Spices",
        "frozen": "Frozen",
        "other": "Other",
    },
    "vi": {
        "produce": "Rau củ",
        "meat": "Thịt",
        "seafood": "Hải sản",
        "dairy": "Sữa & trứng",
        "bakery": "Bánh mì",
        "pantry": "Đồ khô",
        "spices": "Gia vị",
        "frozen": "Đông lạnh",
        "other": "Khác",
    },
}


def _locale_key(language: str) -> str:
    return "vi" if str(language).lower().startswith("vi") else "en"


def _aisle_label(aisle_key: str, language: str) -> str:
    table = _AISLE_LABELS[_locale_key(language)]
    key = aisle_key if aisle_key in AISLE_KEYS else "other"
    return table.get(key, table["other"])


def _coerce_aisle(value: Any) -> str:
    raw = str(value or "").strip().casefold()
    return raw if raw in AISLE_KEYS else "other"


def _align_aisle_keys(count: int, keys: list | None) -> list[str]:
    aligned = [_coerce_aisle(key) for key in (keys or [])]
    if len(aligned) < count:
        aligned.extend(["other"] * (count - len(aligned)))
    return aligned[:count]


def _clean_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def assign_aisles(payload: dict[str, Any]) -> dict[str, Any]:
    lines = [_clean_text(line) for line in (payload.get("ingredients") or []) if _clean_text(line)]
    if not lines:
        return {"aisle_keys": []}
    numbered = "\n".join(f"[{index}] {line}" for index, line in enumerate(lines))
    chain = assign_aisles_prompt | small_llm.with_structured_output(RecipeAisleAssignment)
    result: RecipeAisleAssignment = chain.invoke(
        {"lines_str": numbered, "count": len(lines)}
    )
    return {"aisle_keys": _align_aisle_keys(len(lines), result.aisle_keys)}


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
        keys = _align_aisle_keys(len(lines), recipe.get("aisle_keys"))
        for line, aisle_key in zip(lines, keys):
            indexed.append(
                {
                    "index": len(indexed),
                    "recipe_id": recipe_id,
                    "recipe_title": title,
                    "planned_servings": planned,
                    "estimated_servings": estimated,
                    "line": line,
                    "aisle_key": aisle_key,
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


_MAX_UNIQUE_LINES_PER_ITEM = 3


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

    buckets: dict[str, list[dict[str, Any]]] = {key: [] for key in AISLE_KEYS}
    for row in indexed:
        buckets[row["aisle_key"]].append(row)

    groups = []
    for aisle_key in AISLE_KEYS:
        lines = buckets[aisle_key]
        if not lines:
            continue
        groups.append(
            {
                "aisle_key": aisle_key,
                "aisle": _aisle_label(aisle_key, language),
                "items": _merge_aisle(lines, language),
            }
        )
    return {"groups": groups}
