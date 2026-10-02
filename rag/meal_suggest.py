"""Stateless daily meal suggestions: hybrid retrieve, then reranked top-k per slot."""

from __future__ import annotations

import logging
from typing import Any, Iterable, Optional

from rag.components.explanations import recommendation_reason
from rag.components.language import normalize_language_code
from rag.components.personalize import _haystack, has_behavior, personalize_rerank, term_hit
from rag.components.tools import suggest_recipe
from rag.components.profile import slot_macro_args
from rag.recipe_translation import fetch_recipe_translations, overlay_translation

logger = logging.getLogger(__name__)

SLOTS = ("breakfast", "lunch", "dinner")
SUGGESTION_MIN = 5
SUGGESTION_MAX = 10
MEAL_POOL = 60
COVERAGE_K = 5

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


def meal_slot_queries(payload: dict[str, Any]) -> dict[str, str]:
    """One meal query per slot. Ingredient preferences are applied only in rerank."""
    return {slot: _slot_seed(payload, slot) for slot in SLOTS}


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


def coverage_terms(preferred: list[str] | None, behavioral: Any) -> list[str]:
    """Favorite foods, then the heaviest behavior ingredient when it is not already listed."""
    terms = [term for term in (preferred or []) if term]
    prefs = behavioral if isinstance(behavioral, dict) else {}
    top = _top_terms(prefs.get("ingredient_weights"), limit=1)
    if top:
        name = top[0].lower()
        if name not in terms:
            terms.append(name)
    return terms


def terms_present(hits: list[dict[str, Any]], terms: list[str]) -> set[str]:
    found: set[str] = set()
    for hit in hits:
        haystack = _haystack(hit)
        for term in terms:
            if term not in found and term_hit(term, haystack):
                found.add(term)
    return found


_REQUEST_STOP = {
    "the",
    "and",
    "with",
    "some",
    "have",
    "has",
    "for",
    "from",
    "recipe",
    "recipes",
    "food",
    "dish",
    "want",
    "need",
    "like",
    "please",
    "using",
    "got",
}


def request_tokens(query: str) -> list[str]:
    tokens: list[str] = []
    for raw in str(query or "").lower().replace("_", " ").split():
        word = "".join(ch for ch in raw if ch.isalnum())
        if len(word) >= 3 and word not in _REQUEST_STOP and word not in tokens:
            tokens.append(word)
    return tokens


def coverage_hit_ok(hit: dict[str, Any], term: str, query: str = "") -> bool:
    """The dish must contain the preferred food and, in chat, the user's request."""
    haystack = _haystack(hit)
    if not term or not term_hit(term, haystack):
        return False
    tokens = request_tokens(query)
    if not tokens:
        return True
    return any(term_hit(token, haystack) for token in tokens)


def first_coverage_hit(
    hits: list[dict[str, Any]],
    term: str,
    used: set[str],
    query: str = "",
) -> Optional[dict[str, Any]]:
    for hit in hits:
        rid = _hit_id(hit)
        if not rid or rid in used:
            continue
        if coverage_hit_ok(hit, term, query):
            return hit
    return None


def choose_coverage(
    by_slot: dict[str, Optional[dict[str, Any]]],
) -> Optional[tuple[str, dict[str, Any]]]:
    """Pick the meal whose constrained search matched this food most strongly."""
    best_slot = ""
    best_hit: Optional[dict[str, Any]] = None
    best_key: tuple[float, int] | None = None
    for index, slot in enumerate(SLOTS):
        hit = by_slot.get(slot)
        if not hit:
            continue
        key = (float(hit.get("relevance_score") or 0), index)
        if best_key is None or key > best_key:
            best_key = key
            best_slot = slot
            best_hit = hit
    if best_hit is None:
        return None
    return best_slot, best_hit


def apply_chat_coverage(
    results: list[dict[str, Any]],
    hit: Optional[dict[str, Any]],
    maximum: int = 5,
) -> list[dict[str, Any]]:
    """Keep the user's request in front. One covered favorite may take the last seat."""
    if not hit:
        return results
    rid = _hit_id(hit)
    if not rid:
        return results
    ids = [item_id for item in results if (item_id := _hit_id(item))]
    if rid in ids:
        return results
    ordered = place_coverage(ids, rid, maximum)
    by_id = {item_id: item for item in results if (item_id := _hit_id(item))}
    by_id[rid] = hit
    return [by_id[item_id] for item_id in ordered if item_id in by_id]


def place_coverage(ids: list[str], recipe_id: str, maximum: int) -> list[str]:
    """Keep the intent-matched dishes. A covered favorite fills a free seat or replaces the last one."""
    if not recipe_id or recipe_id in ids:
        return ids
    if len(ids) < maximum:
        return [*ids, recipe_id]
    if not ids:
        return [recipe_id]
    return [*ids[:-1], recipe_id]


def _retrieve_query(
    slot: str,
    query: str,
    diets: list[str],
    exclude_recipe_ids: list[int],
    exclude_recipe_names: list[str],
    user_id: Optional[int] = None,
    excluded_ingredients: Optional[list[str]] = None,
    macro_args: Optional[dict[str, float]] = None,
    limit: int = MEAL_POOL,
) -> list[dict[str, Any]]:
    """Hybrid hits for one query. Preference coverage uses a small limit; the meal pool uses the wide one."""
    base: dict[str, Any] = {
        "search_query": query,
        "search_type": "title",
        "k": limit,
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
        if len(hits) >= limit:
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


def _cover_missing_favorites(
    payload: dict[str, Any],
    pz: dict[str, Any],
    picks: dict[str, list[str]],
    catalogs: dict[str, dict[str, dict[str, Any]]],
    used: set[str],
    diets: list[str],
    exclude_ids: list[int],
    exclude_names: list[str],
) -> None:
    """Second channel: primary meal text plus one missing favorite. One seat per meal."""
    terms = coverage_terms(pz.get("preferred_terms"), pz.get("behavioral_preferences"))
    if not terms:
        return
    selected = [hit for slot in SLOTS for rid in picks.get(slot) or [] if (hit := catalogs.get(slot, {}).get(rid))]
    missing = [term for term in terms if term not in terms_present(selected, terms)]
    open_slots = list(SLOTS)
    for term in missing:
        if not open_slots:
            break
        found: dict[str, Optional[dict[str, Any]]] = {}
        for slot in open_slots:
            query = f"{_slot_seed(payload, slot)} {term}".strip()
            hits = _retrieve_query(
                slot,
                query,
                diets,
                exclude_ids,
                exclude_names,
                user_id=payload.get("user_id"),
                excluded_ingredients=pz.get("excluded_ingredients"),
                macro_args=slot_macro_args(
                    slot,
                    payload.get("calorie_target"),
                    payload.get("protein_target"),
                    payload.get("primary_goal"),
                ),
                limit=COVERAGE_K,
            )
            found[slot] = first_coverage_hit(hits, term, used)
        choice = choose_coverage(found)
        if choice is None:
            continue
        slot, hit = choice
        decorated = _rerank_lane([hit], pz)
        chosen = decorated[0] if decorated else hit
        rid = _hit_id(chosen)
        if not rid:
            continue
        replaced = picks.get(slot) or []
        if replaced and len(replaced) >= SUGGESTION_MAX:
            used.discard(replaced[-1])
        picks[slot] = place_coverage(replaced, rid, SUGGESTION_MAX)
        used.add(rid)
        catalogs.setdefault(slot, {})[rid] = chosen
        open_slots = [name for name in open_slots if name != slot]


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
        hits = _rerank_lane(
            _retrieve_query(
                slot,
                _slot_seed(payload, slot),
                diets,
                exclude_ids,
                exclude_names,
                user_id=payload.get("user_id"),
                excluded_ingredients=pz["excluded_ingredients"],
                macro_args=macro_args,
            ),
            pz,
        )
        picks[slot] = _pick_ranked(hits, used)
        catalogs[slot] = _index_hits(hits)
    _cover_missing_favorites(
        payload,
        pz,
        picks,
        catalogs,
        used,
        diets,
        exclude_ids,
        exclude_names,
    )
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
