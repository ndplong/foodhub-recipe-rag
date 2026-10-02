"""Post-retrieval score fusion. Hard filters stay in the Qdrant query."""

from __future__ import annotations

import math
import re
from typing import Any

CANDIDATE_POOL = 20
MATCH_MIN_CONTRIBUTION = 0.02

LIKE_BONUS = 0.15
LIKE_CAP = 0.30
DISLIKE_PENALTY = 0.25
INGREDIENT_SCALE = 0.40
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
    return f"{result.get('RecipeName', '')} {' '.join(map(str, ner))}".lower()


def _diet_weight(tag: str, weights: dict[str, float]) -> float:
    if tag in weights:
        return weights[tag]
    folded = {key.casefold(): value for key, value in weights.items()}
    return folded.get(str(tag).casefold(), 0.0)


def _positive_shares(
    hits: list[tuple[str, float]],
    signed_sum: float,
    scale: float,
) -> list[dict[str, Any]]:
    if signed_sum <= 0:
        return []
    positive = [(name, weight) for name, weight in hits if weight > 0]
    total = sum(weight for _name, weight in positive)
    if total <= 0:
        return []
    scaled = math.tanh(signed_sum) * scale
    matches = []
    for name, weight in positive:
        contribution = scaled * (weight / total)
        if contribution >= MATCH_MIN_CONTRIBUTION:
            matches.append(
                {
                    "facet": "",
                    "value": name,
                    "contribution": round(contribution, 4),
                }
            )
    return matches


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

    for result in results:
        hay = _haystack(result)
        liked = [term for term in (preferred_terms or []) if term and term_hit(term, hay)]
        disliked = [term for term in (disliked_ingredients or []) if term and term_hit(term, hay)]
        base = (result.get("relevance_score") or 0) / top
        explicit = min(len(liked) * LIKE_BONUS, LIKE_CAP) - len(disliked) * DISLIKE_PENALTY

        ingredient_hits: list[tuple[str, float]] = []
        for term, weight in ingredient_weights.items():
            if term and term_hit(term, hay):
                ingredient_hits.append((term, weight))
        ingredient_sum = sum(weight for _term, weight in ingredient_hits)

        tags = [str(tag) for tag in (result.get("dietary_restrictions") or []) if str(tag).strip()]
        diet_hits = [(tag, _diet_weight(tag, diet_weights)) for tag in tags]
        diet_sum = sum(weight for _tag, weight in diet_hits)

        bands = nutrition_bands(result)
        nutrition_hits = [(band, nutrition_weights.get(band, 0.0)) for band in bands]
        nutrition_sum = sum(weight for _band, weight in nutrition_hits)

        behavior = (
            math.tanh(ingredient_sum) * INGREDIENT_SCALE
            + math.tanh(diet_sum) * DIET_SCALE
            + math.tanh(nutrition_sum) * NUTRITION_SCALE
        )

        matches: list[dict[str, Any]] = []
        for match in _positive_shares(ingredient_hits, ingredient_sum, INGREDIENT_SCALE):
            match["facet"] = "ingredient"
            matches.append(match)
        for match in _positive_shares(diet_hits, diet_sum, DIET_SCALE):
            match["facet"] = "diet"
            matches.append(match)
        for match in _positive_shares(nutrition_hits, nutrition_sum, NUTRITION_SCALE):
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

    return sorted(results, key=lambda result: result["final_score"], reverse=True)
