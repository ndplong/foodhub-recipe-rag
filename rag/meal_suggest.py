"""Stateless daily meal suggestions: hybrid retrieve + one LLM pick."""

from __future__ import annotations

import logging
from typing import Any, Iterable, Optional

from rag.components.language import normalize_language_code
from rag.components.models import small_llm
from rag.components.prompts import meal_day_pick_prompt
from rag.components.state import DayMealPicks
from rag.components.tools import suggest_recipe
from rag.recipe_translation import fetch_recipe_translations, overlay_translation

logger = logging.getLogger(__name__)

SLOTS = ("breakfast", "lunch", "dinner")

_SLOT_SEEDS = {
    "breakfast": "light breakfast",
    "lunch": "balanced lunch",
    "dinner": "satisfying dinner",
}

_DIET_PRIORITY = (
    "Vegan",
    "Vegetarian",
    "Pescetarian",
    "Gluten Free",
    "Dairy Free",
    "Nut Free",
)

_STRICT_DIET_VALUES = {
    "Vegan",
    "Vegetarian",
    "Pescetarian",
    "Gluten Free",
    "Dairy Free",
    "Nut Free",
    "Alcoholic",
    "Non-Alcoholic",
}


def _as_int_ids(values: Optional[Iterable[Any]]) -> list[int]:
    ids: list[int] = []
    seen: set[int] = set()
    for raw in values or []:
        try:
            rid = int(str(raw).strip())
        except (TypeError, ValueError):
            continue
        if rid not in seen:
            seen.add(rid)
            ids.append(rid)
    return ids


def _hard_diet(dietary_restrictions: list[str]) -> Optional[str]:
    tags = {str(tag).strip() for tag in dietary_restrictions if tag}
    for diet in _DIET_PRIORITY:
        if diet in tags:
            return diet
    for tag in tags:
        if tag in _STRICT_DIET_VALUES and tag not in {"Alcoholic", "Non-Alcoholic"}:
            return tag
    return None


def _profile_query_bits(
    dietary_restrictions: list[str],
    primary_goal: Optional[str],
    calorie_target: Optional[int],
    protein_target: Optional[int],
    hard_diet: Optional[str],
) -> str:
    extra_tags = [
        str(tag).strip()
        for tag in dietary_restrictions
        if tag and str(tag).strip() != (hard_diet or "")
    ]
    parts: list[str] = []
    if extra_tags:
        parts.append(" ".join(extra_tags))
    if primary_goal:
        parts.append(str(primary_goal).strip())
    if calorie_target:
        parts.append(f"around {int(calorie_target)} calories")
    if protein_target:
        parts.append(f"high protein {int(protein_target)} grams")
    return " ".join(p for p in parts if p)


def _build_slot_query(slot: str, extra: str) -> str:
    seed = _SLOT_SEEDS.get(slot, slot)
    return f"{seed} {extra}".strip()


def _hit_id(hit: dict[str, Any]) -> Optional[str]:
    raw = hit.get("RecipeId") or hit.get("recipe_id")
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


def _hit_title(hit: dict[str, Any]) -> str:
    return str(
        hit.get("RecipeName")
        or hit.get("title")
        or hit.get("Recipe Name")
        or "Untitled recipe"
    )


def _format_candidates(hits: list[dict[str, Any]]) -> str:
    lines = []
    for hit in hits:
        rid = _hit_id(hit)
        if not rid:
            continue
        diets = hit.get("dietary_restrictions") or []
        diet_str = ", ".join(str(d) for d in diets) if diets else "none"
        lines.append(f"- id={rid} | {_hit_title(hit)} | diets={diet_str}")
    return "\n".join(lines) if lines else "(no candidates)"


def _profile_str(payload: dict[str, Any]) -> str:
    dietary = payload.get("dietary_restrictions") or []
    return "\n".join(
        [
            f"Dietary restrictions: {', '.join(dietary) if dietary else 'none'}",
            f"Primary goal: {payload.get('primary_goal') or 'none'}",
            f"Calorie target: {payload.get('calorie_target') or 'none'}",
            f"Protein target: {payload.get('protein_target') or 'none'}",
            f"Language: {payload.get('language') or 'en'}",
        ]
    )


def _to_recipe_item(hit: dict[str, Any]) -> dict[str, Any]:
    servings = hit.get("estimated_servings")
    if servings is None:
        servings = hit.get("servings")
    try:
        servings = int(servings) if servings is not None else None
        if servings is not None and servings <= 0:
            servings = None
    except (TypeError, ValueError):
        servings = None

    mapped = []
    for item in hit.get("mapped_ingredients") or []:
        if not isinstance(item, dict):
            continue
        mapped_id = item.get("mapped_id")
        if mapped_id is None:
            continue
        mapped.append(
            {
                "mapped_id": int(mapped_id),
                "mapped_name": str(item.get("mapped_name") or ""),
                "total_grams": float(item.get("total_grams") or 0),
                "grams_per_serving": float(item.get("grams_per_serving") or 0),
                "aisle": str(item.get("aisle") or ""),
            }
        )

    ingredients = hit.get("ingredients") or []
    directions = hit.get("directions") or []
    ner = hit.get("ner") or []
    if isinstance(ingredients, str):
        ingredients = [ingredients]
    if isinstance(directions, str):
        directions = [directions]
    if isinstance(ner, str):
        ner = [ner]

    return {
        "recipe_id": _hit_id(hit),
        "title": _hit_title(hit),
        "ingredients": list(ingredients),
        "directions": list(directions),
        "ner": list(ner),
        "estimated_servings": servings,
        "mapped_ingredients": mapped,
        "dietary_restrictions": list(hit.get("dietary_restrictions") or []),
    }


def _localize_recipe_item(item: dict[str, Any], translation: dict[str, Any] | None) -> dict[str, Any]:
    if not translation:
        return item
    title, ingredients, directions = overlay_translation(
        item.get("title") or "",
        list(item.get("ingredients") or []),
        list(item.get("directions") or []),
        translation,
    )
    item["title"] = title
    item["ingredients"] = ingredients
    item["directions"] = directions
    return item


def _index_hits(hits: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for hit in hits:
        rid = _hit_id(hit)
        if rid and rid not in indexed:
            indexed[rid] = hit
    return indexed


def _retrieve_slot(
    slot: str,
    extra_query: str,
    diet: Optional[str],
    exclude_recipe_ids: list[int],
    exclude_recipe_names: list[str],
    k: int,
    user_id: Optional[int] = None,
) -> list[dict[str, Any]]:
    query = _build_slot_query(slot, extra_query)
    retrieve_k = max(k * 4, 20)
    args: dict[str, Any] = {
        "search_query": query,
        "search_type": "title",
        "k": retrieve_k,
        "user_id": user_id,
    }
    if exclude_recipe_names:
        args["past_suggestions"] = exclude_recipe_names
    if exclude_recipe_ids:
        args["exclude_recipe_ids"] = exclude_recipe_ids
    if diet:
        args["diet"] = diet
    try:
        results = suggest_recipe.invoke(args)
    except Exception:
        logger.exception("Hybrid retrieve failed for slot=%s query=%r", slot, query)
        return []
    return [hit for hit in (results or []) if isinstance(hit, dict) and _hit_id(hit)]


def _fill_from_rank(
    wanted: int,
    ranked_ids: list[str],
    chosen: list[str],
    used: set[str],
) -> list[str]:
    out = list(chosen)
    for rid in ranked_ids:
        if len(out) >= wanted:
            break
        if rid in used:
            continue
        out.append(rid)
        used.add(rid)
    return out[:wanted]


def _pick_ids(
    payload: dict[str, Any],
    by_slot: dict[str, list[dict[str, Any]]],
    k: int,
) -> dict[str, list[str]]:
    ranked = {
        slot: [rid for rid in (_hit_id(hit) for hit in hits) if rid]
        for slot, hits in by_slot.items()
    }
    used: set[str] = set()
    picked: dict[str, list[str]] = {slot: [] for slot in SLOTS}

    try:
        chain = meal_day_pick_prompt | small_llm.with_structured_output(DayMealPicks)
        result: DayMealPicks = chain.invoke(
            {
                "k": k,
                "profile_str": _profile_str(payload),
                "breakfast_candidates": _format_candidates(by_slot["breakfast"]),
                "lunch_candidates": _format_candidates(by_slot["lunch"]),
                "dinner_candidates": _format_candidates(by_slot["dinner"]),
            }
        )
        valid = {slot: set(ranked[slot]) for slot in SLOTS}
        for slot in SLOTS:
            for raw in getattr(result, slot, []) or []:
                rid = str(raw).strip()
                if rid in valid[slot] and rid not in used:
                    picked[slot].append(rid)
                    used.add(rid)
                if len(picked[slot]) >= k:
                    break
    except Exception:
        logger.exception("LLM meal-day pick failed; falling back to retrieval rank")

    for slot in SLOTS:
        picked[slot] = _fill_from_rank(k, ranked[slot], picked[slot], used)
    return picked


def suggest_day(payload: dict[str, Any]) -> dict[str, Any]:
    k = int(payload.get("k") or 5)
    k = max(1, min(k, 10))
    dietary = [str(t) for t in (payload.get("dietary_restrictions") or []) if t]
    hard_diet = _hard_diet(dietary)
    extra_query = _profile_query_bits(
        dietary,
        payload.get("primary_goal"),
        payload.get("calorie_target"),
        payload.get("protein_target"),
        hard_diet,
    )
    exclude_ids = _as_int_ids(payload.get("exclude_recipe_ids"))
    exclude_names = [
        str(n).strip() for n in (payload.get("exclude_recipe_names") or []) if n
    ]

    by_slot: dict[str, list[dict[str, Any]]] = {}
    for slot in SLOTS:
        by_slot[slot] = _retrieve_slot(
            slot,
            extra_query,
            hard_diet,
            exclude_ids,
            exclude_names,
            k,
            user_id=payload.get("user_id"),
        )

    picks = _pick_ids(payload, by_slot, k)
    catalogs = {slot: _index_hits(by_slot[slot]) for slot in SLOTS}
    locale = normalize_language_code(payload.get("language"))
    wanted_ids = [rid for slot in SLOTS for rid in picks[slot]]
    translations = fetch_recipe_translations(wanted_ids, locale)

    out: dict[str, list[dict[str, Any]]] = {}
    for slot in SLOTS:
        items = []
        for rid in picks[slot]:
            hit = catalogs[slot].get(rid)
            if hit:
                item = _to_recipe_item(hit)
                trans = None
                try:
                    trans = translations.get(int(rid))
                except (TypeError, ValueError):
                    trans = None
                items.append(_localize_recipe_item(item, trans))
        out[slot] = items
    return out
