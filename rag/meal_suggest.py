"""Stateless daily meal suggestions: hybrid retrieve, then reranked top-k per slot."""

from __future__ import annotations

import logging
from datetime import date
from typing import Any, Iterable, Optional

from rag.components.explanations import recommendation_reason
from rag.components.language import normalize_language_code
from rag.components.personalize import CANDIDATE_POOL, _haystack, has_behavior, personalize_rerank, term_hit
from rag.components.tools import suggest_recipe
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


def preference_query_terms(payload: dict[str, Any]) -> list[str]:
    """Phrases the retriever must see. Rerank cannot add a dish the query never fetched."""
    prefs = payload.get("behavioral_preferences") or {}
    if not isinstance(prefs, dict):
        prefs = {}
    bits = _top_terms(prefs.get("ingredient_weights"), limit=2)
    for food in _clean_strs(payload.get("favorite_foods")):
        if len(bits) >= 3:
            break
        if food not in bits:
            bits.append(food)
    for band in _top_terms(prefs.get("nutrition_affinity"), limit=1):
        phrase = _NUTRITION_QUERY.get(band)
        if phrase and phrase not in bits:
            bits.append(phrase)
    return bits


def preference_query_bits(payload: dict[str, Any]) -> str:
    return " ".join(preference_query_terms(payload))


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


def _rotation_origin(payload: dict[str, Any]) -> int:
    """Slide the ingredient window by one seat per slot, and by a full day after that."""
    raw = payload.get("suggestion_date")
    if raw is None or raw == "":
        return 0
    if hasattr(raw, "toordinal"):
        ordinal = raw.toordinal()
    else:
        try:
            ordinal = date.fromisoformat(str(raw)[:10]).toordinal()
        except ValueError:
            return 0
    return ordinal * len(SLOTS)


def _strongest_ingredient(payload: dict[str, Any]) -> str:
    prefs = payload.get("behavioral_preferences") or {}
    if not isinstance(prefs, dict):
        return ""
    terms = _top_terms(prefs.get("ingredient_weights"), limit=1)
    if not terms:
        return ""
    return terms[0].lower()


def _candidate_terms(payload: dict[str, Any]) -> list[str]:
    """Declared foods, then the heaviest behavior ingredient when it is not already declared."""
    terms = _clean_strs(payload.get("favorite_foods"))
    behavior = _strongest_ingredient(payload)
    if behavior and behavior not in terms:
        terms.append(behavior)
    return terms


def slot_focus_terms(payload: dict[str, Any], k: Optional[int] = None) -> dict[str, list[str]]:
    """Up to k foods per slot. The window slides one seat per slot when more foods than seats exist."""
    if k is None:
        k = SUGGESTION_MAX
    terms = _candidate_terms(payload)
    origin = _rotation_origin(payload)
    focused: dict[str, list[str]] = {}
    for index, slot in enumerate(SLOTS):
        if not terms:
            focused[slot] = []
            continue
        width = min(k, len(terms))
        start = (origin + index) % len(terms)
        focused[slot] = [terms[(start + offset) % len(terms)] for offset in range(width)]
    return focused


def _slot_seed(payload: dict[str, Any], slot: str) -> str:
    return _build_slot_query(slot, _meal_context(payload))


def meal_slot_queries(payload: dict[str, Any]) -> dict[str, list[str]]:
    """One query per seated food. Foods are not blended into one sentence."""
    queries: dict[str, list[str]] = {}
    for slot, terms in slot_focus_terms(payload).items():
        seed = _slot_seed(payload, slot)
        if not terms:
            queries[slot] = [seed]
            continue
        slot_queries: list[str] = []
        for term in terms:
            focused = f"{seed} {term}".strip()
            if focused not in slot_queries:
                slot_queries.append(focused)
        queries[slot] = slot_queries
    return queries


def merge_search_query(search_query: str, terms: list[str]) -> str:
    """Keep the user's request first, then add preference phrases it does not already contain."""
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


def _retrieve_query(
    slot: str,
    query: str,
    diets: list[str],
    exclude_recipe_ids: list[int],
    exclude_recipe_names: list[str],
    min_hits: int,
    user_id: Optional[int] = None,
    excluded_ingredients: Optional[list[str]] = None,
    macro_args: Optional[dict[str, float]] = None,
) -> list[dict[str, Any]]:
    """Raw hybrid hits for one query. Each ingredient lane is reranked on its own."""
    base: dict[str, Any] = {
        "search_query": query,
        "search_type": "title",
        "k": CANDIDATE_POOL,
        "user_id": user_id,
    }
    if exclude_recipe_names:
        base["past_suggestions"] = exclude_recipe_names
    if exclude_recipe_ids:
        base["exclude_recipe_ids"] = exclude_recipe_ids
    if diets:
        base["diets"] = diets
    if excluded_ingredients:
        base["excluded_ingredients"] = excluded_ingredients

    attempts = [{**base, **macro_args}, base] if macro_args else [base]
    hits: list[dict[str, Any]] = []
    seen: set[str] = set()
    for args in attempts:
        try:
            results = suggest_recipe.invoke(args)
        except Exception:
            logger.exception("Hybrid retrieve failed for slot=%s query=%r", slot, query)
            results = []
        for hit in results or []:
            rid = _hit_id(hit) if isinstance(hit, dict) else None
            if rid and rid not in seen:
                seen.add(rid)
                hits.append(hit)
        if len(hits) >= min_hits:
            break
    return hits


def _rerank_lane(hits: list[dict[str, Any]], pz: dict[str, Any]) -> list[dict[str, Any]]:
    if not hits:
        return []
    if pz.get("preferred_terms") or pz.get("disliked_ingredients") or has_behavior(pz.get("behavioral_preferences")):
        return personalize_rerank(
            hits,
            pz.get("preferred_terms"),
            pz.get("disliked_ingredients"),
            pz.get("behavioral_preferences"),
        )
    return hits


def _retrieve_lanes(
    slot: str,
    terms: list[str],
    seed: str,
    diets: list[str],
    exclude_recipe_ids: list[int],
    exclude_recipe_names: list[str],
    user_id: Optional[int] = None,
    excluded_ingredients: Optional[list[str]] = None,
    macro_args: Optional[dict[str, float]] = None,
    pz: Optional[dict[str, Any]] = None,
) -> list[tuple[str, list[dict[str, Any]]]]:
    personal = pz or {}
    labels = terms or [""]
    lanes: list[tuple[str, list[dict[str, Any]]]] = []
    for term in labels:
        query = f"{seed} {term}".strip()
        hits = _retrieve_query(
            slot,
            query,
            diets,
            exclude_recipe_ids,
            exclude_recipe_names,
            CANDIDATE_POOL,
            user_id=user_id,
            excluded_ingredients=excluded_ingredients,
            macro_args=macro_args,
        )
        lanes.append((term, _rerank_lane(hits, personal)))
    return lanes


def _first_unused(hits: list[dict[str, Any]], used: set[str]) -> Optional[str]:
    for hit in hits:
        rid = _hit_id(hit)
        if rid and rid not in used:
            return rid
    return None


def _matches_any(hit: dict[str, Any], terms: list[str]) -> bool:
    haystack = _haystack(hit)
    return any(term_hit(term, haystack) for term in terms if term)


def _pull_hits(
    chosen: list[Optional[str]],
    hits: list[dict[str, Any]],
    used: set[str],
    terms: list[str],
) -> None:
    """Replace an empty ingredient seat. Do not add dishes beyond those seats."""
    for hit in hits:
        if None not in chosen:
            return
        rid = _hit_id(hit)
        if not rid or rid in used or _matches_any(hit, terms):
            continue
        chosen[chosen.index(None)] = rid
        used.add(rid)


def _append_until(
    picked: list[str],
    hits: list[dict[str, Any]],
    used: set[str],
    minimum: int,
    terms: list[str],
    skip_matching: bool,
) -> None:
    for hit in hits:
        if len(picked) >= minimum:
            return
        rid = _hit_id(hit)
        if not rid or rid in used:
            continue
        if skip_matching and _matches_any(hit, terms):
            continue
        picked.append(rid)
        used.add(rid)


def _pick_slot(
    lanes: list[tuple[str, list[dict[str, Any]]]],
    open_hits: list[dict[str, Any]],
    used: set[str],
    minimum: int = SUGGESTION_MIN,
    maximum: int = SUGGESTION_MAX,
) -> list[str]:
    """One top dish per ingredient, at least `minimum` and at most `maximum`."""
    terms = [term for term, _hits in lanes if term]
    chosen: list[Optional[str]] = []
    for _term, hits in lanes:
        if len(chosen) >= maximum:
            break
        rid = _first_unused(hits, used)
        chosen.append(rid)
        if rid:
            used.add(rid)

    _pull_hits(chosen, open_hits, used, terms)
    picked = [rid for rid in chosen if rid]
    if len(picked) < minimum:
        _append_until(picked, open_hits, used, minimum, terms, skip_matching=True)
    if len(picked) < minimum:
        for _term, hits in lanes:
            _append_until(picked, hits, used, minimum, terms, skip_matching=False)
            if len(picked) >= minimum:
                break
    if len(picked) < minimum:
        _append_until(picked, open_hits, used, minimum, terms, skip_matching=False)
    return picked[:maximum]


def _winner_count(lanes: list[tuple[str, list[dict[str, Any]]]], used: set[str]) -> int:
    seen = set(used)
    count = 0
    for _term, hits in lanes:
        rid = _first_unused(hits, seen)
        if not rid:
            continue
        seen.add(rid)
        count += 1
    return count


def _has_empty_lane(lanes: list[tuple[str, list[dict[str, Any]]]], used: set[str]) -> bool:
    seen = set(used)
    for _term, hits in lanes:
        rid = _first_unused(hits, seen)
        if not rid:
            return True
        seen.add(rid)
    return False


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
    focused = slot_focus_terms(payload, SUGGESTION_MAX)
    retrieve_kwargs = {
        "diets": diets,
        "exclude_recipe_ids": exclude_ids,
        "exclude_recipe_names": exclude_names,
        "user_id": payload.get("user_id"),
        "excluded_ingredients": pz["excluded_ingredients"],
        "pz": pz,
    }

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
        seed = _slot_seed(payload, slot)
        lanes = _retrieve_lanes(
            slot,
            focused[slot],
            seed,
            macro_args=macro_args,
            **retrieve_kwargs,
        )
        open_hits: list[dict[str, Any]] = []
        if focused[slot] and (
            _has_empty_lane(lanes, used) or _winner_count(lanes, used) < SUGGESTION_MIN
        ):
            open_hits = _rerank_lane(
                _retrieve_query(
                    slot,
                    seed,
                    diets,
                    exclude_ids,
                    exclude_names,
                    CANDIDATE_POOL,
                    user_id=payload.get("user_id"),
                    excluded_ingredients=pz["excluded_ingredients"],
                    macro_args=macro_args,
                ),
                pz,
            )
        picks[slot] = _pick_slot(lanes, open_hits, used)
        catalogs[slot] = _index_hits([hit for _term, hits in lanes for hit in hits] + open_hits)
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
