"""Map each ingredient line with the LLM, then merge rows that share a key."""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

from rag.components.models import small_llm
from rag.components.prompts import shopping_list_map_prompt
from rag.components.state import MappedShoppingLine, ShoppingListMapping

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

_AISLE_ALIASES = {
    "vegetables": "produce",
    "vegetable": "produce",
    "veg": "produce",
    "fruit": "produce",
    "fruits": "produce",
    "produce": "produce",
    "meat": "meat",
    "poultry": "meat",
    "seafood": "seafood",
    "fish": "seafood",
    "dairy": "dairy",
    "dairy eggs": "dairy",
    "eggs": "dairy",
    "bakery": "bakery",
    "bread": "bakery",
    "pantry": "pantry",
    "dry goods": "pantry",
    "spices": "spices",
    "seasoning": "spices",
    "condiments": "spices",
    "frozen": "frozen",
    "other": "other",
}

_COUNT_UNITS = {"", "count", "piece", "pieces", "item", "items", "each", "egg", "eggs"}
_MAP_CHUNK = 28


def _locale_key(language: str) -> str:
    return "vi" if str(language).lower().startswith("vi") else "en"


def _aisle_label(aisle_key: str, language: str) -> str:
    table = _AISLE_LABELS[_locale_key(language)]
    return table.get(aisle_key, table["other"])


def _norm_key(value: str) -> str:
    return " ".join(str(value).casefold().split()) or "item"


def _norm_aisle(value: str) -> str:
    raw = " ".join(str(value).casefold().replace("&", " ").replace("/", " ").split())
    if raw in AISLE_KEYS:
        return raw
    if raw in _AISLE_ALIASES:
        return _AISLE_ALIASES[raw]
    for key in AISLE_KEYS:
        if raw.startswith(key + " ") or raw.startswith(key + "-"):
            return key
    return "other"


def _format_amount(amount: float, unit: str) -> str:
    if amount <= 0:
        return ""
    if abs(amount - round(amount)) < 0.05:
        number = str(int(round(amount)))
    else:
        number = f"{amount:.2f}".rstrip("0").rstrip(".")
    unit_text = " ".join(str(unit).split())
    if unit_text.casefold() in _COUNT_UNITS:
        return number
    return f"{number} {unit_text}".strip()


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
        for line in recipe.get("ingredients") or []:
            text = str(line).strip()
            if not text:
                continue
            indexed.append(
                {
                    "index": len(indexed),
                    "recipe_id": recipe_id,
                    "recipe_title": title,
                    "planned_servings": planned,
                    "estimated_servings": estimated,
                    "line": text,
                }
            )
    return indexed


def _format_indexed(lines: list[dict[str, Any]]) -> str:
    blocks = []
    for row in lines:
        extra = f"planned {row['planned_servings']} servings"
        if row.get("estimated_servings"):
            extra += f", recipe yields {row['estimated_servings']}"
        blocks.append(
            f"[{row['index']}] recipe_id={row['recipe_id']} {row['recipe_title']} ({extra}) | {row['line']}"
        )
    return "\n".join(blocks)


def _map_chunk(lines: list[dict[str, Any]], language: str) -> list[MappedShoppingLine]:
    if not lines:
        return []
    chain = shopping_list_map_prompt | small_llm.with_structured_output(ShoppingListMapping)
    result: ShoppingListMapping = chain.invoke(
        {
            "language": language,
            "lines_str": _format_indexed(lines),
        }
    )
    allowed = {int(row["index"]) for row in lines}
    mapped: list[MappedShoppingLine] = []
    seen: set[int] = set()
    for item in result.items or []:
        try:
            index = int(item.index)
        except (TypeError, ValueError):
            continue
        if index not in allowed or index in seen:
            continue
        key = _norm_key(item.key or item.name)
        name = str(item.name or "").strip()
        if not key or not name:
            continue
        try:
            amount = float(item.amount or 0)
        except (TypeError, ValueError):
            amount = 0.0
        mapped.append(
            MappedShoppingLine(
                index=index,
                key=key,
                name=name,
                aisle_key=_norm_aisle(item.aisle_key),
                amount=max(amount, 0.0),
                unit=str(item.unit or "").strip(),
            )
        )
        seen.add(index)
    return mapped


def _merge_mapped(
    mapped: list[MappedShoppingLine],
    indexed: list[dict[str, Any]],
    language: str,
) -> list[dict[str, Any]]:
    by_index = {int(row["index"]): row for row in indexed}
    buckets: dict[str, dict[str, Any]] = {}
    aisle_votes: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    unit_votes: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for item in mapped:
        source = by_index.get(item.index)
        if source is None:
            continue
        key = _norm_key(item.key)
        bucket = buckets.setdefault(
            key,
            {
                "key": key.replace(" ", "-"),
                "name": item.name.strip(),
                "amount": 0.0,
                "unit": item.unit,
                "aisle_key": _norm_aisle(item.aisle_key),
                "sources": [],
            },
        )
        bucket["amount"] += float(item.amount or 0)
        aisle_votes[key][_norm_aisle(item.aisle_key)] += 1
        unit_key = " ".join(str(item.unit).casefold().split()) or "count"
        unit_votes[key][unit_key] += 1
        bucket["sources"].append(
            {
                "recipe_id": source["recipe_id"],
                "recipe_title": source["recipe_title"],
                "servings": source["planned_servings"],
                "line": source["line"],
            }
        )

    for key, bucket in buckets.items():
        votes = aisle_votes.get(key) or {}
        if votes:
            bucket["aisle_key"] = max(votes.items(), key=lambda pair: pair[1])[0]
        units = unit_votes.get(key) or {}
        if units:
            bucket["unit"] = max(units.items(), key=lambda pair: pair[1])[0]
        if bucket["unit"] == "count":
            bucket["unit"] = ""
        bucket["quantity_text"] = _format_amount(bucket.pop("amount"), bucket.pop("unit"))
        bucket["aisle"] = _aisle_label(bucket["aisle_key"], language)

    grouped: dict[str, dict[str, Any]] = {}
    for bucket in buckets.values():
        aisle_key = bucket["aisle_key"]
        group = grouped.setdefault(
            aisle_key,
            {
                "aisle_key": aisle_key,
                "aisle": _aisle_label(aisle_key, language),
                "items": [],
            },
        )
        group["items"].append(
            {
                "key": bucket["key"],
                "name": bucket["name"],
                "quantity_text": bucket["quantity_text"],
                "sources": bucket["sources"],
            }
        )

    out = []
    for aisle_key in AISLE_KEYS:
        group = grouped.get(aisle_key)
        if not group or not group["items"]:
            continue
        group["items"].sort(key=lambda row: str(row.get("name") or "").casefold())
        out.append(group)
    return out


def group_shopping_list(payload: dict[str, Any]) -> dict[str, Any]:
    recipes = [row for row in (payload.get("recipes") or []) if isinstance(row, dict)]
    language = str(payload.get("language") or "en").strip() or "en"
    indexed = _index_lines(recipes)
    if not indexed:
        return {"groups": []}

    mapped_by_index: dict[int, MappedShoppingLine] = {}
    pending = list(indexed)
    for _attempt in range(2):
        if not pending:
            break
        for start in range(0, len(pending), _MAP_CHUNK):
            chunk = pending[start : start + _MAP_CHUNK]
            try:
                for item in _map_chunk(chunk, language):
                    mapped_by_index[item.index] = item
            except Exception:
                logger.exception("LLM shopping-list map chunk failed")
        pending = [row for row in indexed if row["index"] not in mapped_by_index]

    mapped = [mapped_by_index[row["index"]] for row in indexed if row["index"] in mapped_by_index]
    if not mapped:
        return {"groups": []}
    return {"groups": _merge_mapped(mapped, indexed, language)}
