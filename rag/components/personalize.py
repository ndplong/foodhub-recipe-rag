"""Post-retrieval score fusion. Hard filters stay in the Qdrant query."""

from __future__ import annotations

import re
from typing import Any

CANDIDATE_POOL = 20
MATCH_MIN_CONTRIBUTION = 0.02

LIKE_BONUS = 0.15
LIKE_CAP = 0.30
DISLIKE_PENALTY = 0.25
# Unique scale that maximizes the worst-case margin on the 100-case policy
# in eval/run_weight_calibration.py. A higher scale lets a weak meal match win.
INGREDIENT_SCALE = 0.22
DIET_SCALE = 0.15
NUTRITION_SCALE = 0.15

HIGH_PROTEIN_G = 25.0
LOW_CALORIE_KCAL = 400.0
HIGH_CARB_G = 45.0
LOW_FAT_G = 10.0


def term_hit(term: str, haystack: str) -> bool:
    return bool(re.search(rf"\b{re.escape(term.lower())}", haystack))


def _float_map(raw: Any) -> dict[str, float]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, float] = {}
    for key, value in raw.items():
        try:
            out[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return out


def has_behavior(prefs: Any) -> bool:
    if not isinstance(prefs, dict):
        return False
    for key in ("ingredient_weights", "diet_affinity", "nutrition_affinity"):
        weights = _float_map(prefs.get(key))
        if any(abs(value) > 1e-9 for value in weights.values()):
            return True
    return False


def _num(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def nutrition_bands(payload: dict[str, Any]) -> list[str]:
    bands: list[str] = []
    protein = _num(payload.get("protein_g"))
    calories = _num(payload.get("calories_kcal"))
    carbs = _num(payload.get("carbs_g"))
    fat = _num(payload.get("fat_g"))
    if protein is not None and protein >= HIGH_PROTEIN_G:
        bands.append("high_protein")
    if calories is not None and calories <= LOW_CALORIE_KCAL:
        bands.append("low_calorie")
    if carbs is not None and carbs >= HIGH_CARB_G:
        bands.append("high_carb")
    if fat is not None and fat <= LOW_FAT_G:
        bands.append("low_fat")
    return bands


def _haystack(result: dict[str, Any]) -> str:
    ner = result.get("ner") or result.get("ingredients") or []
    if isinstance(ner, str):
        ner = [ner]
    name = result.get("RecipeName") or result.get("title") or ""
    return f"{name} {' '.join(map(str, ner))}".lower()


_FOOD_STOP = {"i", "have", "has", "and", "with", "the", "a", "an", "some", "of", "for", "using", "use"}
_MIN_FOOD_POOL = 5


def _food_tokens(query: str) -> list[str]:
    tokens = [token for token in str(query or "").replace(",", " ").casefold().split() if token]
    foods = [token for token in tokens if token not in _FOOD_STOP]
    return foods or tokens


def _matching_foods(hits: list[dict[str, Any]], foods: list[str]) -> list[dict[str, Any]]:
    if not foods:
        return list(hits)
    return [
        hit
        for hit in hits
        if all(term_hit(token, _haystack(hit)) for token in foods)
    ]


def keep_requested_foods(hits: list[dict[str, Any]], query: str) -> list[dict[str, Any]]:
    """Drop recipes that miss a food the user actually asked for, such as rice."""
    return _matching_foods(hits, _food_tokens(query))


def relax_requested_foods(hits: list[dict[str, Any]], query: str) -> list[dict[str, Any]]:
    """Require every requested food, then drop the last one until more than 5 hits or one food remains."""
    foods = _food_tokens(query)
    if not foods:
        return list(hits)
    active = list(foods)
    kept = _matching_foods(hits, active)
    while len(kept) <= _MIN_FOOD_POOL and len(active) > 1:
        active = active[:-1]
        kept = _matching_foods(hits, active)
    if active != foods:
        print(f"--- FOOD FILTER: relaxed {foods} -> {active} ({len(kept)} hits) ---")
    return kept


def _diet_weight(tag: str, weights: dict[str, float]) -> float:
    if tag in weights:
        return weights[tag]
    folded = {key.casefold(): value for key, value in weights.items()}
    return folded.get(str(tag).casefold(), 0.0)


def _positive_total(weights: dict[str, float]) -> float:
    return sum(value for value in weights.values() if value > 0)


def facet_component(matched_sum: float, profile_total: float, scale: float) -> float:
    """Share of this profile facet the recipe covered, then the facet's rank weight.

    A raw weight of 25 and a raw weight of 3 used to both saturate tanh.
    Dividing by the user's own positive total keeps those weights comparable.
    """
    if matched_sum <= 0 or profile_total <= 0:
        return 0.0
    return min(matched_sum / profile_total, 1.0) * scale


def _positive_shares(
    hits: list[tuple[str, float]],
    component: float,
) -> list[dict[str, Any]]:
    if component <= 0:
        return []
    positive = [(name, weight) for name, weight in hits if weight > 0]
    total = sum(weight for _name, weight in positive)
    if total <= 0:
        return []
    matches = []
    for name, weight in positive:
        contribution = component * (weight / total)
        if contribution >= MATCH_MIN_CONTRIBUTION:
            matches.append(
                {
                    "facet": "",
                    "value": name,
                    "contribution": round(contribution, 4),
                }
            )
    return matches


def _top_names(hits: list[tuple[str, float]], limit: int = 3) -> list[str]:
    positive = [(name, weight) for name, weight in hits if weight > 0]
    positive.sort(key=lambda item: item[1], reverse=True)
    return [name for name, _weight in positive[:limit]]


def personalize_rerank(
    results: list[dict[str, Any]],
    preferred_terms: list[str] | None,
    disliked_ingredients: list[str] | None,
    behavioral_preferences: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    if not results:
        return []

    prefs = behavioral_preferences or {}
    ingredient_weights = {key.lower(): value for key, value in _float_map(prefs.get("ingredient_weights")).items()}
    diet_weights = _float_map(prefs.get("diet_affinity"))
    nutrition_weights = _float_map(prefs.get("nutrition_affinity"))
    top = max((result.get("relevance_score") or 0) for result in results) or 1.0
    ingredient_total = _positive_total(ingredient_weights)
    diet_total = _positive_total(diet_weights)
    nutrition_total = _positive_total(nutrition_weights)

    for index, result in enumerate(results):
        hay = _haystack(result)
        liked = [term for term in (preferred_terms or []) if term and term_hit(term, hay)]
        disliked = [term for term in (disliked_ingredients or []) if term and term_hit(term, hay)]
        base = (result.get("relevance_score") or 0) / top
        explicit = min(len(liked) * LIKE_BONUS, LIKE_CAP) - len(disliked) * DISLIKE_PENALTY

        ingredient_hits = [
            (term, weight)
            for term, weight in ingredient_weights.items()
            if term and weight > 0 and term_hit(term, hay)
        ]
        ingredient_sum = sum(weight for _term, weight in ingredient_hits)
        ingredient_component = facet_component(ingredient_sum, ingredient_total, INGREDIENT_SCALE)

        tags = [str(tag) for tag in (result.get("dietary_restrictions") or []) if str(tag).strip()]
        diet_hits = [
            (tag, weight)
            for tag in tags
            if (weight := _diet_weight(tag, diet_weights)) > 0
        ]
        diet_sum = sum(weight for _tag, weight in diet_hits)
        diet_component = facet_component(diet_sum, diet_total, DIET_SCALE)

        bands = nutrition_bands(result)
        nutrition_hits = [
            (band, weight)
            for band in bands
            if (weight := nutrition_weights.get(band, 0.0)) > 0
        ]
        nutrition_sum = sum(weight for _band, weight in nutrition_hits)
        nutrition_component = facet_component(nutrition_sum, nutrition_total, NUTRITION_SCALE)
        behavior = ingredient_component + diet_component + nutrition_component

        matches: list[dict[str, Any]] = []
        for match in _positive_shares(ingredient_hits, ingredient_component):
            match["facet"] = "ingredient"
            matches.append(match)
        for match in _positive_shares(diet_hits, diet_component):
            match["facet"] = "diet"
            matches.append(match)
        for match in _positive_shares(nutrition_hits, nutrition_component):
            match["facet"] = "nutrition"
            matches.append(match)
        if liked:
            bonus = min(len(liked) * LIKE_BONUS, LIKE_CAP)
            per_term = bonus / len(liked)
            if per_term >= MATCH_MIN_CONTRIBUTION:
                for term in liked:
                    matches.append(
                        {
                            "facet": "favorite_food",
                            "value": term,
                            "contribution": round(per_term, 4),
                        }
                    )

        result["personalization"] = {
            "liked_matches": liked,
            "disliked_matches": disliked,
            "matches": matches,
        }
        result["final_score"] = base + explicit + behavior
        result["score_breakdown"] = {
            "retrieval_rank": index + 1,
            "relevance": round(base, 4),
            "explicit": round(explicit, 4),
            "ingredient": round(ingredient_component, 4),
            "diet": round(diet_component, 4),
            "nutrition": round(nutrition_component, 4),
            "behavior": round(behavior, 4),
            "final_score": round(result["final_score"], 4),
            "matched_ingredients": _top_names(ingredient_hits),
            "matched_diets": _top_names(diet_hits),
            "matched_nutrition": _top_names(nutrition_hits),
        }

    ranked = sorted(results, key=lambda result: result["final_score"], reverse=True)
    for index, result in enumerate(ranked):
        breakdown = result["score_breakdown"]
        breakdown["rerank_rank"] = index + 1
        breakdown["rank_delta"] = breakdown["retrieval_rank"] - index - 1
    return ranked
