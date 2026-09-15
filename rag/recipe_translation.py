"""Lookup catalog recipe translations (ingredients + directions) from Qdrant."""

from __future__ import annotations

import logging
from typing import Any, Iterable, Optional

from qdrant_client.http import models as qdrant_models

from config import RECIPE_TRANSLATION_COLLECTION_NAME
from rag.components.language import normalize_language_code

logger = logging.getLogger(__name__)


def _as_recipe_id(raw: Any) -> Optional[int]:
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _payload_to_translation(payload: dict[str, Any], recipe_id: int) -> dict[str, Any]:
    ingredients = payload.get("ingredients") or []
    directions = payload.get("directions") or []
    if isinstance(ingredients, str):
        ingredients = [ingredients]
    if isinstance(directions, str):
        directions = [directions]
    return {
        "RecipeId": payload.get("RecipeId", recipe_id),
        "locale": str(payload.get("locale") or ""),
        "title": str(payload.get("RecipeName") or payload.get("title") or ""),
        "ingredients": [str(item) for item in ingredients],
        "directions": [str(item) for item in directions],
    }


def overlay_translation(
    title: str,
    ingredients: list[str],
    directions: list[str],
    translation: Optional[dict[str, Any]],
) -> tuple[str, list[str], list[str]]:
    """Replace title/ingredients/directions when a catalog translation exists."""
    if not translation:
        return title, ingredients, directions
    next_title = str(translation.get("title") or title)
    next_ings = translation.get("ingredients")
    next_dirs = translation.get("directions")
    return (
        next_title,
        list(next_ings) if next_ings else ingredients,
        list(next_dirs) if next_dirs else directions,
    )


def fetch_recipe_translations(
    recipe_ids: Iterable[Any],
    locale: str | None,
) -> dict[int, dict[str, Any]]:
    """Return RecipeId -> translation for a non-English locale."""
    code = normalize_language_code(locale)
    if code == "en":
        return {}

    ids: list[int] = []
    seen: set[int] = set()
    for raw in recipe_ids:
        rid = _as_recipe_id(raw)
        if rid is None or rid in seen:
            continue
        seen.add(rid)
        ids.append(rid)
    if not ids:
        return {}

    try:
        from rag.components.models import qdrant_client
    except Exception:
        logger.debug("Qdrant client unavailable for recipe translations", exc_info=True)
        return {}

    try:
        if not qdrant_client.collection_exists(RECIPE_TRANSLATION_COLLECTION_NAME):
            return {}
        points = qdrant_client.retrieve(
            collection_name=RECIPE_TRANSLATION_COLLECTION_NAME,
            ids=ids,
            with_payload=True,
            with_vectors=False,
        )
    except Exception:
        logger.debug("recipe_translations retrieve failed", exc_info=True)
        return {}

    found: dict[int, dict[str, Any]] = {}
    for point in points or []:
        payload = point.payload or {}
        if normalize_language_code(payload.get("locale")) != code:
            continue
        rid = _as_recipe_id(payload.get("RecipeId") or point.id)
        if rid is None:
            continue
        found[rid] = _payload_to_translation(payload, rid)

    missing = [rid for rid in ids if rid not in found]
    if not missing:
        return found

    try:
        records, _ = qdrant_client.scroll(
            collection_name=RECIPE_TRANSLATION_COLLECTION_NAME,
            scroll_filter=qdrant_models.Filter(
                must=[
                    qdrant_models.FieldCondition(
                        key="RecipeId",
                        match=qdrant_models.MatchAny(any=missing),
                    ),
                    qdrant_models.FieldCondition(
                        key="locale",
                        match=qdrant_models.MatchValue(value=code),
                    ),
                ]
            ),
            limit=len(missing),
            with_payload=True,
            with_vectors=False,
        )
    except Exception:
        logger.debug("recipe_translations scroll failed", exc_info=True)
        return found

    for point in records or []:
        payload = point.payload or {}
        rid = _as_recipe_id(payload.get("RecipeId") or point.id)
        if rid is None:
            continue
        found[rid] = _payload_to_translation(payload, rid)
    return found


def fetch_recipe_translation(
    recipe_id: Any, locale: str | None
) -> Optional[dict[str, Any]]:
    rid = _as_recipe_id(recipe_id)
    if rid is None:
        return None
    return fetch_recipe_translations([rid], locale).get(rid)


def localized_recipe_copy(
    recipe: dict[str, Any], locale: str | None
) -> tuple[str, list[str], list[str]]:
    """Title, ingredients, directions in `locale` when a catalog row exists."""
    title = str(recipe.get("RecipeName") or recipe.get("title") or "")
    ingredients = list(recipe.get("ingredients") or [])
    directions = list(recipe.get("directions") or [])
    if isinstance(ingredients, str):
        ingredients = [ingredients]
    if isinstance(directions, str):
        directions = [directions]
    ingredients = [str(item) for item in ingredients]
    directions = [str(item) for item in directions]

    trans = fetch_recipe_translation(
        recipe.get("RecipeId") or recipe.get("recipe_id"), locale
    )
    return overlay_translation(title, ingredients, directions, trans)
