"""Incremental recipe upsert/delete for Qdrant (user CRUD sync)."""

from __future__ import annotations

import logging
from typing import Any, Optional

from qdrant_client.http import models as qdrant_models

from config import RECIPE_COLLECTION_NAME
from rag.components.embeddings import embedding_model
from rag.components.models import qdrant_client

logger = logging.getLogger(__name__)


def ensure_recipe_visibility_indexes() -> None:
    """Create payload indexes used for private/public filtering (idempotent)."""
    if not qdrant_client.collection_exists(RECIPE_COLLECTION_NAME):
        return
    for field_name, schema in (
        ("visibility", qdrant_models.PayloadSchemaType.KEYWORD),
        ("owner_id", qdrant_models.PayloadSchemaType.INTEGER),
    ):
        try:
            qdrant_client.create_payload_index(
                collection_name=RECIPE_COLLECTION_NAME,
                field_name=field_name,
                field_schema=schema,
            )
        except Exception as exc:  # noqa: BLE001
            # Index may already exist
            logger.debug("Payload index %s: %s", field_name, exc)


def _build_page_content(title: str, ingredients: list, directions: list) -> str:
    ing = ", ".join(str(x) for x in (ingredients or []))
    dirs = " ".join(str(x) for x in (directions or []))
    return f"Recipe: {title}. Ingredients: {ing}. Instructions: {dirs}."


def upsert_recipe_document(payload: dict[str, Any]) -> dict[str, Any]:
    """Map ingredients if needed, then embed and upsert. Point id = recipe_id."""
    from rag.ingredient_mapper import (
        build_recipe_nutrition,
        ensure_mapped_aisles,
        load_catalog_index,
        map_ingredient_lines,
    )

    recipe_id = int(payload["recipe_id"])
    title = str(payload.get("title") or "Untitled")
    ingredients = [str(line).strip() for line in (payload.get("ingredients") or []) if str(line).strip()]
    directions = list(payload.get("directions") or [])
    visibility = str(payload.get("visibility") or "public")
    owner_id = payload.get("owner_id")
    if owner_id is not None:
        owner_id = int(owner_id)

    ner = [str(item) for item in (payload.get("ner") or [])]
    servings = payload.get("estimated_servings")
    mapped = list(payload.get("mapped_ingredients") or [])
    remap = bool(payload.get("remap"))
    require_all = bool(payload.get("require_all", True))
    catalog = load_catalog_index()
    if remap or not mapped:
        from rag.mapping_reuse import find_reused_mapping

        reused = find_reused_mapping(ingredients)
        if reused:
            ner = list(reused.get("ner") or [])
            mapped = list(reused["mapped_ingredients"])
            if reused.get("estimated_servings"):
                servings = reused["estimated_servings"]
            logger.info(
                "Reused mapped_ingredients for recipe_id=%s from %s id=%s (%s lines)",
                recipe_id,
                reused.get("source"),
                reused.get("source_id"),
                len(mapped),
            )
        else:
            logger.info(
                "Mapping %s ingredient lines for recipe_id=%s remap=%s require_all=%s",
                len(ingredients),
                recipe_id,
                remap,
                require_all,
            )
            ingredients, ner, mapped, servings = map_ingredient_lines(
                ingredients,
                estimated_servings=servings,
                ner=ner or None,
                catalog=catalog,
                require_all=require_all,
            )

    mapped = ensure_mapped_aisles(mapped, catalog)
    nutritions = build_recipe_nutrition(
        mapped,
        servings=servings,
        catalog=catalog,
        display_ingredients=ingredients,
    )

    page_content = _build_page_content(title, ingredients, directions)
    encoded = embedding_model.encode(
        [page_content],
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )
    dense = encoded["dense_vecs"][0].tolist()
    sparse_weights = encoded["lexical_weights"][0]
    sparse = qdrant_models.SparseVector(
        indices=[int(k) for k in sparse_weights.keys()],
        values=[float(v) for v in sparse_weights.values()],
    )

    qdrant_payload = {
        "RecipeId": recipe_id,
        "RecipeName": title,
        "estimated_servings": servings or 1,
        "ingredients": ingredients,
        "directions": directions,
        "ner": ner,
        "dietary_restrictions": list(payload.get("dietary_restrictions") or []),
        "mapped_ingredients": mapped,
        "visibility": visibility,
        "owner_id": owner_id,
        "page_content": page_content,
    }

    ensure_recipe_visibility_indexes()

    qdrant_client.upsert(
        collection_name=RECIPE_COLLECTION_NAME,
        points=[
            qdrant_models.PointStruct(
                id=recipe_id,
                payload=qdrant_payload,
                vector={"dense": dense, "sparse": sparse},
            )
        ],
    )
    return {
        "ok": True,
        "recipe_id": recipe_id,
        "ingredients": ingredients,
        "ner": ner,
        "estimated_servings": servings,
        "mapped_ingredients": mapped,
        "nutritions": nutritions,
    }


def delete_recipe_document(recipe_id: int) -> dict[str, Any]:
    if not qdrant_client.collection_exists(RECIPE_COLLECTION_NAME):
        return {"ok": True, "recipe_id": recipe_id, "deleted": False}
    qdrant_client.delete(
        collection_name=RECIPE_COLLECTION_NAME,
        points_selector=qdrant_models.PointIdsList(points=[int(recipe_id)]),
    )
    return {"ok": True, "recipe_id": recipe_id, "deleted": True}


def visibility_filter(user_id: Optional[int]) -> qdrant_models.Filter:
    """Allow public + legacy catalog (no visibility field) + caller's private recipes.

    Catalog points ingested before visibility metadata often have *no* `visibility`
    key. Matching `visibility == public` or `IsNull(visibility)` misses those, so
    only `owner_id == user` matched — RAG returned only the user's recipes.

    Correct rule: exclude `visibility == private` unless `owner_id == user_id`.
    Missing/absent visibility is treated as public.
    """
    not_private = qdrant_models.Filter(
        must_not=[
            qdrant_models.FieldCondition(
                key="visibility",
                match=qdrant_models.MatchValue(value="private"),
            )
        ]
    )

    if user_id is None:
        return not_private

    return qdrant_models.Filter(
        min_should=qdrant_models.MinShould(
            conditions=[
                not_private,
                qdrant_models.FieldCondition(
                    key="owner_id",
                    match=qdrant_models.MatchValue(value=int(user_id)),
                ),
            ],
            min_count=1,
        )
    )
