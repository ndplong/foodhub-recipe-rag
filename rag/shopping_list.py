"""Stateless grocery grouping: one structured LLM call over planned recipes."""

from __future__ import annotations

import logging
import re
from typing import Any

from rag.components.models import small_llm
from rag.components.prompts import shopping_list_group_prompt
from rag.components.state import ShoppingListGroups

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


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(text).casefold()).strip("-")
    return slug[:80] or "item"


def _format_recipes(recipes: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for recipe in recipes:
        rid = recipe.get("recipe_id")
        title = str(recipe.get("title") or f"Recipe {rid}")
        planned = recipe.get("planned_servings") or 1
        estimated = recipe.get("estimated_servings")
        header = f"Recipe {rid} — {title} (planned {planned} servings"
        if estimated:
            header += f", recipe yields {estimated}"
        header += ")"
        lines = [str(line).strip() for line in (recipe.get("ingredients") or []) if str(line).strip()]
        body = "\n".join(f"- {line}" for line in lines) or "- (no ingredients)"
        blocks.append(f"{header}\n{body}")
    return "\n\n".join(blocks) if blocks else "(no recipes)"


def _normalize_groups(raw: ShoppingListGroups, recipes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {}
    for recipe in recipes:
        try:
            by_id[int(recipe["recipe_id"])] = recipe
        except (KeyError, TypeError, ValueError):
            continue

    grouped: dict[str, dict[str, Any]] = {}
    for group in raw.groups or []:
        aisle_key = str(getattr(group, "aisle_key", None) or "other")
        if aisle_key not in AISLE_KEYS:
            aisle_key = "other"
        bucket = grouped.setdefault(
            aisle_key,
            {
                "aisle_key": aisle_key,
                "aisle": str(group.aisle or "").strip(),
                "items": [],
            },
        )
        if group.aisle and not bucket["aisle"]:
            bucket["aisle"] = str(group.aisle).strip()
        for item in group.items or []:
            name = str(item.name or "").strip()
            if not name:
                continue
            sources = []
            for source in item.sources or []:
                try:
                    recipe_id = int(source.recipe_id)
                except (TypeError, ValueError):
                    continue
                recipe = by_id.get(recipe_id)
                title = str(
                    source.recipe_title
                    or (recipe or {}).get("title")
                    or f"Recipe {recipe_id}"
                )
                line = str(source.line or "").strip()
                servings = float(source.servings or (recipe or {}).get("planned_servings") or 1)
                sources.append(
                    {
                        "recipe_id": recipe_id,
                        "recipe_title": title,
                        "servings": servings,
                        "line": line,
                    }
                )
            if not sources:
                continue
            key = _slug(item.key or name)
            bucket["items"].append(
                {
                    "key": key,
                    "name": name,
                    "quantity_text": str(item.quantity_text or "").strip(),
                    "sources": sources,
                }
            )

    out = []
    for aisle_key in AISLE_KEYS:
        bucket = grouped.get(aisle_key)
        if not bucket or not bucket["items"]:
            continue
        bucket["items"].sort(key=lambda row: str(row.get("name") or "").casefold())
        out.append(bucket)
    return out


def group_shopping_list(payload: dict[str, Any]) -> dict[str, Any]:
    recipes = [row for row in (payload.get("recipes") or []) if isinstance(row, dict)]
    language = str(payload.get("language") or "en").strip() or "en"
    if not recipes:
        return {"groups": []}

    try:
        chain = shopping_list_group_prompt | small_llm.with_structured_output(
            ShoppingListGroups
        )
        result: ShoppingListGroups = chain.invoke(
            {
                "language": language,
                "recipes_str": _format_recipes(recipes),
            }
        )
        groups = _normalize_groups(result, recipes)
    except Exception:
        logger.exception("LLM shopping-list grouping failed")
        return {"groups": []}
    return {"groups": groups}
