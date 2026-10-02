"""Short recommendation reasons built only from reranker match evidence."""

from __future__ import annotations

from typing import Any

from rag.components.language import is_vietnamese

_NUTRITION_TAIL = {
    "vi": {
        "high_protein": "nhiều protein",
        "low_calorie": "ít calo",
        "high_carb": "nhiều carb",
        "low_fat": "ít chất béo",
    },
    "en": {
        "high_protein": "higher protein",
        "low_calorie": "fewer calories",
        "high_carb": "more carbs",
        "low_fat": "less fat",
    },
}


def _top_matches(matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    positive = [
        match
        for match in matches
        if isinstance(match, dict) and float(match.get("contribution") or 0) > 0
    ]
    positive.sort(key=lambda match: float(match.get("contribution") or 0), reverse=True)
    return positive[:2]


def recommendation_reason(matches: list[dict[str, Any]] | None, language: str | None) -> str | None:
    top = _top_matches(list(matches or []))
    if not top:
        return None
    vi = is_vietnamese(language)
    tails = _NUTRITION_TAIL["vi" if vi else "en"]
    ingredient = next((match for match in top if match.get("facet") == "ingredient"), None)
    nutrition = next((match for match in top if match.get("facet") == "nutrition"), None)
    if ingredient and nutrition and len(top) == 2:
        tail = tails.get(str(nutrition.get("value")), str(nutrition.get("value")))
        value = ingredient.get("value")
        if vi:
            return f"Bạn thường chọn món có {value} và {tail}."
        return f"You often choose recipes with {value} and {tail}."

    sentences = [_sentence(match, vi, tails) for match in top]
    return " ".join(sentence for sentence in sentences if sentence)


def _sentence(match: dict[str, Any], vi: bool, tails: dict[str, str]) -> str:
    facet = str(match.get("facet") or "")
    value = str(match.get("value") or "").strip()
    if not value:
        return ""
    if facet == "ingredient":
        if vi:
            return f"Bạn thường chọn món có {value}."
        return f"You often choose recipes with {value}."
    if facet == "nutrition":
        tail = tails.get(value, value.replace("_", " "))
        if vi:
            return f"Bạn thường chọn món {tail}."
        return f"You often choose recipes with {tail}."
    if facet == "diet":
        if vi:
            return f"Khớp chế độ {value} mà bạn hay tương tác."
        return f"Matches the {value} recipes you tend to interact with."
    if facet == "favorite_food":
        if vi:
            return f"Khớp món bạn đã chọn thích: {value}."
        return f"Matches a food you like: {value}."
    return ""
