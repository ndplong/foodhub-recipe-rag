"""Stateless daily meal suggestions: hybrid retrieve, then reranked top-k per slot."""

from __future__ import annotations

import logging
from typing import Any, Iterable, Optional

from rag.components.explanations import recommendation_reason
from rag.components.language import normalize_language_code
from rag.components.personalize import CANDIDATE_POOL, has_behavior, personalize_rerank
from rag.components.tools import search_recipes_batch
from rag.components.profile import slot_macro_args
from rag.recipe_translation import fetch_recipe_translations, overlay_translation

logger = logging.getLogger(__name__)

SLOTS = ("breakfast", "lunch", "dinner")
SUGGESTION_MIN = 5
SUGGESTION_MAX = 10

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

def _as_list(values: Any) -> list[Any]:
    if values is None:
        return []
    if isinstance(values, (str, bytes)):
        return [values]
    return list(values)

def _clean_strs(values: Optional[Iterable[Any]]) -> list[str]:
    return list(dict.fromkeys(str(v).strip().lower() for v in values or [] if str(v).strip()))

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
    hard_diet: Optional[str],
) -> str:
    extra_tags = [
        str(tag).strip()
        for tag in dietary_restrictions
        if tag
        and str(tag).strip() in _STRICT_DIET_VALUES
        and str(tag).strip() not in {"Alcoholic", "Non-Alcoholic"}
        and str(tag).strip() != (hard_diet or "")
    ]
    parts: list[str] = []
    if extra_tags:
        parts.append(" ".join(extra_tags))
    if primary_goal:
        parts.append(str(primary_goal).strip().replace("_", " "))
    return " ".join(p for p in parts if p)


def _build_slot_query(slot: str, extra: str) -> str:
    seed = _SLOT_SEEDS.get(slot, slot)
    return f"{seed} {extra}".strip()


def _top_terms(weights: Any, limit: int, min_ratio: float = 0.5) -> list[str]:
    """Keep the heaviest labels. Drop a label far below the strongest one."""
    if not isinstance(weights, dict) or limit <= 0:
        return []
    scored: list[tuple[str, float]] = []
    for key, value in weights.items():
        name = " ".join(str(key).split()).strip()
        try:
            weight = float(value)
        except (TypeError, ValueError):
            continue
        if name and weight > 0:
            scored.append((name, weight))
    if not scored:
        return []
    scored.sort(key=lambda item: (-item[1], item[0]))
    ceiling = scored[0][1]
    return [name for name, weight in scored if weight >= ceiling * min_ratio][:limit]


_NUTRITION_QUERY = {
    "high_protein": "high protein",
    "low_calorie": "low calorie",
    "high_carb": "high carb",
    "low_fat": "low fat",
}


def _nutrition_phrase(payload: dict[str, Any]) -> str:
    prefs = payload.get("behavioral_preferences") or {}
    if not isinstance(prefs, dict):
        return ""
    bands = _top_terms(prefs.get("nutrition_affinity"), limit=1)
    if not bands:
        return ""
    return _NUTRITION_QUERY.get(bands[0], "")


def _meal_context(payload: dict[str, Any]) -> str:
    """Goal, extra diet tags, and nutrition. No ingredient, so one food cannot own the query."""
    dietary = [str(t) for t in _as_list(payload.get("dietary_restrictions")) if t]
    return " ".join(
        part
        for part in (
            _profile_query_bits(dietary, payload.get("primary_goal"), _hard_diet(dietary)),
            _nutrition_phrase(payload),
        )
        if part
    )


def _slot_seed(payload: dict[str, Any], slot: str) -> str:
    return _build_slot_query(slot, _meal_context(payload))


def preference_query_terms(payload: dict[str, Any]) -> list[str]:
    """Favorite foods, then strong behavior foods, then one nutrition phrase."""
    prefs = payload.get("behavioral_preferences") or {}
    if not isinstance(prefs, dict):
        prefs = {}
    terms = _clean_strs(payload.get("favorite_foods"))
    for term in _top_terms(prefs.get("ingredient_weights"), limit=2):
        if term not in terms:
            terms.append(term)
    for band in _top_terms(prefs.get("nutrition_affinity"), limit=1):
        phrase = _NUTRITION_QUERY.get(band)
        if phrase and phrase not in terms:
            terms.append(phrase)
    return terms


def merge_search_query(search_query: str, terms: list[str]) -> str:
    """Keep the meal or the user's request first, then add preference phrases it does not already contain."""
    base = " ".join(str(search_query or "").split())
    if not base:
        return ""
    folded = base.casefold()
    extra: list[str] = []
    for term in terms:
        phrase = " ".join(str(term).split())
        if phrase and phrase.casefold() not in folded:
            extra.append(phrase)
            folded = f"{folded} {phrase.casefold()}"
    return " ".join([base, *extra])


def meal_slot_queries(payload: dict[str, Any]) -> dict[str, str]:
    """One query per meal: the meal text, then the user's foods."""
    terms = preference_query_terms(payload)
    return {slot: merge_search_query(_slot_seed(payload, slot), terms) for slot in SLOTS}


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


def _to_recipe_item(hit: dict[str, Any], language: str | None = None) -> dict[str, Any]:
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
        "recommendation_reason": recommendation_reason(
            (hit.get("personalization") or {}).get("matches") or [],
            language,
            hit.get("score_breakdown"),
        ),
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


def _filter_args(
    diets: list[str],
    exclude_recipe_ids: list[int],
    exclude_recipe_names: list[str],
    user_id: Optional[int],
    excluded_ingredients: Optional[list[str]],
    macro_args: Optional[dict[str, float]],
    limit: int,
) -> dict[str, Any]:
    args: dict[str, Any] = {
        "search_type": "title",
        "k": limit,
        "user_id": user_id,
    }
    if exclude_recipe_names:
        args["past_suggestions"] = exclude_recipe_names
    if exclude_recipe_ids:
        args["exclude_recipe_ids"] = exclude_recipe_ids
    if diets:
        args["diets"] = diets
    if excluded_ingredients:
        args["excluded_ingredients"] = excluded_ingredients
    if macro_args:
        args.update(macro_args)
    return args


def _retrieve_one(
    slot: str,
    query: str,
    diets: list[str],
    exclude_recipe_ids: list[int],
    exclude_recipe_names: list[str],
    user_id: Optional[int] = None,
    excluded_ingredients: Optional[list[str]] = None,
    macro_args: Optional[dict[str, float]] = None,
    limit: int = CANDIDATE_POOL,
) -> list[dict[str, Any]]:
    """One Qdrant query. A short macro result is filled by a second query without macros."""
    if not str(query or "").strip():
        return []
    shared = dict(
        diets=diets,
        exclude_recipe_ids=exclude_recipe_ids,
        exclude_recipe_names=exclude_recipe_names,
        user_id=user_id,
        excluded_ingredients=excluded_ingredients,
        limit=limit,
    )

    def run(macros: Optional[dict[str, float]]) -> list[dict[str, Any]]:
        try:
            grouped = search_recipes_batch([query], **_filter_args(macro_args=macros, **shared))
        except Exception:
            logger.exception("Hybrid retrieve failed for slot=%s query=%r", slot, query)
            return []
        return list(grouped[0] if grouped else [])

    hits = run(macro_args)
    if not macro_args or len(hits) >= limit:
        return hits
    seen = {_hit_id(hit) for hit in hits if _hit_id(hit)}
    for hit in run(None):
        rid = _hit_id(hit)
        if rid and rid not in seen and len(hits) < limit:
            seen.add(rid)
            hits.append(hit)
    return hits


def _pick_ranked(
    hits: list[dict[str, Any]],
    used: set[str],
    minimum: int = SUGGESTION_MIN,
    maximum: int = SUGGESTION_MAX,
) -> list[str]:
    """Keep rerank order. Return up to `maximum`, and at least `minimum` when the pool has them."""
    picked: list[str] = []
    limit = maximum if len(hits) >= minimum else len(hits)
    limit = min(limit, maximum)
    for hit in hits:
        if len(picked) >= limit:
            break
        rid = _hit_id(hit)
        if not rid or rid in used or rid in picked:
            continue
        picked.append(rid)
        used.add(rid)
    return picked


def suggest_day(payload: dict[str, Any]) -> dict[str, Any]:
    dietary = [str(t) for t in _as_list(payload.get("dietary_restrictions")) if t]
    diets = [t for t in dietary if t in _STRICT_DIET_VALUES and t not in {"Alcoholic", "Non-Alcoholic"}]
    exclude_ids = _as_int_ids(payload.get("exclude_recipe_ids") or [])
    exclude_names = [
        str(n).strip() for n in (payload.get("exclude_recipe_names") or []) if n
    ]
    pz = {
        "excluded_ingredients": _clean_strs(payload.get("excluded_ingredients")),
        "preferred_terms": _clean_strs(payload.get("favorite_foods")),
        "disliked_ingredients": _clean_strs(payload.get("disliked_ingredients")),
        "behavioral_preferences": payload.get("behavioral_preferences") or {},
    }
    queries = meal_slot_queries(payload)
    picks: dict[str, list[str]] = {}
    catalogs: dict[str, dict[str, dict[str, Any]]] = {}
    used: set[str] = set()
    for slot in SLOTS:
        macro_args = slot_macro_args(
            slot,
            payload.get("calorie_target"),
            payload.get("protein_target"),
            payload.get("primary_goal"),
        )

        hits = _retrieve_one(
            slot,
            queries[slot],
            diets,
            exclude_ids,
            exclude_names,
            user_id=payload.get("user_id"),
            excluded_ingredients=pz["excluded_ingredients"],
            macro_args=macro_args,
        )
        if (
            pz["preferred_terms"]
            or pz["disliked_ingredients"]
            or has_behavior(pz["behavioral_preferences"])
        ):
            hits = personalize_rerank(
                hits,
                pz["preferred_terms"],
                pz["disliked_ingredients"],
                pz["behavioral_preferences"],
            )
        picks[slot] = _pick_ranked(hits, used)
        catalogs[slot] = _index_hits(hits)
    locale = normalize_language_code(payload.get("language"))
    wanted_ids = [rid for slot in SLOTS for rid in picks[slot]]
    translations = fetch_recipe_translations(wanted_ids, locale)

    out: dict[str, list[dict[str, Any]]] = {}
    for slot in SLOTS:
        items = []
        for rid in picks[slot]:
            hit = catalogs[slot].get(rid)
            if hit:
                item = _to_recipe_item(hit, locale)
                trans = None
                try:
                    trans = translations.get(int(rid))
                except (TypeError, ValueError):
                    trans = None
                items.append(_localize_recipe_item(item, trans))
        out[slot] = items
    return out
