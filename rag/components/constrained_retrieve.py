"""User query is required. Each preference is a separate search that must still satisfy it."""

from __future__ import annotations

from typing import Any, Callable

from rag.components.personalize import has_behavior, personalize_rerank, term_hit

# Meal and occasion words are the query itself. They do not have to appear in a recipe.
_MEAL_STYLE = frozenset({
    "breakfast",
    "lunch",
    "dinner",
    "dish",
    "dishes",
    "meal",
    "meals",
    "supper",
    "brunch",
    "light",
    "balanced",
    "satisfying",
    "something",
})
_FILLER = frozenset({"and", "or", "with", "for", "a", "an", "the", "of", "to", "in"})


def content_tokens(query: str) -> list[str]:
    text = str(query or "").replace(",", " ")
    return [token for token in text.casefold().split() if token and token not in _FILLER]


def required_tokens(query: str) -> list[str]:
    """Food words the recipe must contain. Meal and style words are not required."""
    return [token for token in content_tokens(query) if token not in _MEAL_STYLE]


def is_semantic_query(query: str, search_type: str) -> bool:
    """A meal or style phrase is matched by similarity. A named food must appear."""
    if search_type == "ingredients":
        return not required_tokens(query)
    return not required_tokens(query)


def retrieval_lanes(base: str, terms: list[str]) -> list[str]:
    """Original query first, then the same query plus one preference at a time."""
    text = " ".join(str(base or "").split())
    lanes: list[str] = []
    if text:
        lanes.append(text)
    folded = text.casefold()
    for term in terms:
        phrase = " ".join(str(term).split())
        if not phrase or phrase.casefold() in folded:
            continue
        lane = f"{text} {phrase}".strip()
        if lane not in lanes:
            lanes.append(lane)
            folded = f"{folded} {phrase.casefold()}"
    return lanes


def _hit_id(hit: dict[str, Any]) -> str | None:
    raw = hit.get("RecipeId") or hit.get("recipe_id")
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


def _haystack(hit: dict[str, Any]) -> str:
    ner = hit.get("ner") or hit.get("ingredients") or []
    if isinstance(ner, str):
        ner = [ner]
    name = hit.get("RecipeName") or hit.get("title") or ""
    return f"{name} {' '.join(map(str, ner))}".lower()


def matches_required_tokens(hit: dict[str, Any], tokens: list[str]) -> bool:
    if not tokens:
        return True
    haystack = _haystack(hit)
    return all(term_hit(token, haystack) for token in tokens)


def gate_hits(
    base_hits: list[dict[str, Any]],
    extra_hits: list[dict[str, Any]],
    scores: dict[str, float],
    gate_query: str,
    search_type: str,
) -> list[dict[str, Any]]:
    """Keep base hits that satisfy the user query, and preference hits that do too.

    Ingredient and dish queries must contain the user's food words.
    Meal and style queries stay when they are at least as close to the original
    phrase as the weakest base hit.
    """
    base_ids: list[str] = []
    by_id: dict[str, dict[str, Any]] = {}
    for hit in base_hits:
        rid = _hit_id(hit)
        if not rid or rid in by_id:
            continue
        by_id[rid] = dict(hit)
        base_ids.append(rid)
    extra_ids: list[str] = []
    for hit in extra_hits:
        rid = _hit_id(hit)
        if not rid or rid in by_id:
            continue
        by_id[rid] = dict(hit)
        extra_ids.append(rid)

    if is_semantic_query(gate_query, search_type):
        base_scores = [scores[rid] for rid in base_ids if rid in scores]
        floor = min(base_scores) if base_scores else None
        kept_ids = list(base_ids)
        for rid in extra_ids:
            if floor is None or scores.get(rid, -1.0) >= floor:
                kept_ids.append(rid)
    else:
        tokens = required_tokens(gate_query)
        kept_ids = [
            rid for rid in [*base_ids, *extra_ids] if matches_required_tokens(by_id[rid], tokens)
        ]

    kept = [by_id[rid] for rid in kept_ids]
    for hit in kept:
        rid = _hit_id(hit)
        if rid in scores:
            hit["relevance_score"] = scores[rid]
    kept.sort(key=lambda hit: float(hit.get("relevance_score") or 0), reverse=True)
    return kept


def search_with_preferences(
    queries: list[str],
    gate_query: str,
    search_type: str,
    retrieve_batch: Callable[[list[str]], list[list[dict[str, Any]]]],
    rescore: Callable[[str, list[int]], dict[str, float]],
    preferred_terms: list[str] | None,
    disliked_ingredients: list[str] | None,
    behavioral_preferences: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Search the user query and each preference together, gate, and rerank once."""
    if not queries or not str(queries[0] or "").strip():
        return []
    grouped = retrieve_batch(queries) or []
    while len(grouped) < len(queries):
        grouped.append([])
    base_hits = list(grouped[0] or [])
    extra_hits = [hit for group in grouped[1:] for hit in (group or [])]

    ids: list[int] = []
    seen: set[int] = set()
    for hit in [*base_hits, *extra_hits]:
        rid = _hit_id(hit)
        if not rid:
            continue
        try:
            point_id = int(rid)
        except (TypeError, ValueError):
            continue
        if point_id not in seen:
            seen.add(point_id)
            ids.append(point_id)
    scores = rescore(gate_query, ids) if ids else {}
    gated = gate_hits(base_hits, extra_hits, scores, gate_query, search_type)
    if not gated:
        return []
    if preferred_terms or disliked_ingredients or has_behavior(behavioral_preferences):
        return personalize_rerank(
            gated,
            preferred_terms,
            disliked_ingredients,
            behavioral_preferences,
        )
    return gated
