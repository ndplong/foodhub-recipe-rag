"""User query is required. Each preference is a separate search that must still satisfy it."""

from __future__ import annotations

from typing import Any, Callable

from rag.components.personalize import has_behavior, personalize_rerank, term_hit


def query_tokens(query: str) -> list[str]:
    text = str(query or "").replace(",", " ")
    return [token for token in text.casefold().split() if token]


def retrieval_lanes(
    base: str,
    foods: list[str],
    nutrition: list[str] | None = None,
    *,
    keep_base: bool,
    combine: list[str] | None = None,
) -> list[str]:
    """One lane per food, then those foods together.

    keep_base is true for a named food or a meal: "rice egg chicken".
    A request that names no food searches the foods themselves: "egg", "chicken",
    "egg chicken". The vague sentence is not sent to Qdrant.
    """
    text = " ".join(str(base or "").split())
    prefix = text if keep_base and text else ""
    lanes: list[str] = [prefix] if prefix else []
    folded = prefix.casefold()
    kept_foods: list[str] = []
    for phrase in _phrases(foods):
        lane = _append_lane(lanes, prefix, phrase, folded)
        if lane is None:
            continue
        folded = f"{folded} {phrase.casefold()}"
        kept_foods.append(phrase)
    for phrase in _phrases(nutrition or []):
        if _append_lane(lanes, prefix, phrase, folded) is not None:
            folded = f"{folded} {phrase.casefold()}"
    group = _phrases(kept_foods if combine is None else combine)
    group = [phrase for phrase in group if phrase.casefold() not in prefix.casefold()]
    if len(group) >= 2:
        combo = f"{prefix} {' '.join(group)}".strip()
        if combo not in lanes:
            lanes.append(combo)
    if not lanes and text:
        lanes.append(text)
    return lanes


def _phrases(terms: list[str]) -> list[str]:
    phrases: list[str] = []
    for term in terms:
        phrase = " ".join(str(term).split())
        if phrase and phrase not in phrases:
            phrases.append(phrase)
    return phrases


def _append_lane(lanes: list[str], base: str, phrase: str, folded: str) -> str | None:
    if phrase.casefold() in folded:
        return None
    lane = f"{base} {phrase}".strip()
    if lane in lanes:
        return None
    lanes.append(lane)
    return lane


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
    *,
    require_terms: bool,
) -> list[dict[str, Any]]:
    """Keep hits that still satisfy the original request.

    A named food must contain those words. A meal or a request that names no
    food stays when it is at least as close to that phrase as the weakest base hit.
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

    if not require_terms:
        base_scores = [scores[rid] for rid in base_ids if rid in scores]
        floor = min(base_scores) if base_scores else None
        kept_ids = list(base_ids)
        for rid in extra_ids:
            if floor is None or scores.get(rid, -1.0) >= floor:
                kept_ids.append(rid)
    else:
        tokens = query_tokens(gate_query)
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
    require_terms: bool,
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
    scores = rescore(gate_query, ids) if ids and str(gate_query or "").strip() else {}
    gated = gate_hits(
        base_hits, extra_hits, scores, gate_query, require_terms=require_terms
    )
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
