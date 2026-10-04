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


def recommendation_reason(
    matches: list[dict[str, Any]] | None,
    language: str | None,
    breakdown: dict[str, Any] | None = None,
) -> str | None:
    top = _top_matches(list(matches or []))
    vi = is_vietnamese(language)
    tails = _NUTRITION_TAIL["vi" if vi else "en"]
    sentence = ""
    if top:
        ingredient = next((match for match in top if match.get("facet") == "ingredient"), None)
        nutrition = next((match for match in top if match.get("facet") == "nutrition"), None)
        if ingredient and nutrition and len(top) == 2:
            tail = tails.get(str(nutrition.get("value")), str(nutrition.get("value")))
            value = ingredient.get("value")
            sentence = (
                f"Bạn thường chọn món có {value} và {tail}."
                if vi
                else f"You often choose recipes with {value} and {tail}."
            )
        else:
            sentence = " ".join(
                part for part in (_sentence(match, vi, tails) for match in top) if part
            )
    decision = _decision_line(breakdown, vi) if breakdown else ""
    text = " ".join(part for part in (sentence, decision) if part)
    return text or None


def _fmt(value: Any) -> str:
    return f"{float(value or 0):.2f}"


def _decision_line(breakdown: dict[str, Any], vi: bool) -> str:
    retrieval = int(breakdown.get("retrieval_rank") or 0)
    rerank = int(breakdown.get("rerank_rank") or 0)
    if retrieval and rerank and retrieval != rerank:
        move = (
            f"Từ hạng tìm kiếm {retrieval} lên hạng {rerank}."
            if retrieval > rerank
            else f"Từ hạng tìm kiếm {retrieval} xuống hạng {rerank}."
        ) if vi else f"Search rank {retrieval} moved to {rerank}."
    elif rerank:
        move = f"Giữ hạng {rerank}." if vi else f"Stays at rank {rerank}."
    else:
        move = ""
    bits = [f"{'liên quan' if vi else 'relevance'} {_fmt(breakdown.get('relevance'))}"]
    behavior = float(breakdown.get("behavior") or 0)
    if behavior > 0:
        details = []
        if float(breakdown.get("ingredient") or 0) >= 0.005:
            names = ", ".join(breakdown.get("matched_ingredients") or [])
            label = f"{'nguyên liệu' if vi else 'ingredients'} {_fmt(breakdown.get('ingredient'))}"
            details.append(f"{label} ({names})" if names else label)
        if float(breakdown.get("diet") or 0) >= 0.005:
            names = ", ".join(breakdown.get("matched_diets") or [])
            label = f"{'chế độ ăn' if vi else 'diet'} {_fmt(breakdown.get('diet'))}"
            details.append(f"{label} ({names})" if names else label)
        if float(breakdown.get("nutrition") or 0) >= 0.005:
            names = ", ".join(breakdown.get("matched_nutrition") or [])
            label = f"{'dinh dưỡng' if vi else 'nutrition'} {_fmt(breakdown.get('nutrition'))}"
            details.append(f"{label} ({names})" if names else label)
        bits.append(f"{'hành vi' if vi else 'behavior'} {_fmt(behavior)}: {'; '.join(details)}")
    else:
        bits.append("không có điểm hành vi" if vi else "no behavior score")
    body = "; ".join(bits)
    return f"{move} {body}.".strip()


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
