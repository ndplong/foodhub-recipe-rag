import ast
import json
from pathlib import Path
from typing import List, Optional, Union
import os

import pandas as pd
from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.http import models
from tqdm import tqdm

from config import (
    INGREDIENT_COLLECTION_NAME,
    INGREDIENT_EMBEDDING_MODEL_NAME,
    EMBEDDING_DEVICE,
    INGREDIENTS_CSV,
    QDRANT_URL,
    RECIPE_COLLECTION_NAME,
    RECIPE_TRANSLATION_COLLECTION_NAME,
    RECIPE_TRANSLATIONS_CSV,
    RECIPES_CSV,
    REGISTRY_FILE,
    ID_MAP_FILE
)
from rag.aisle import aisle_for_mapped_id
from rag.components.embeddings import get_embedding_model

DEFAULT_PROPS = {
    "category": "produce_medium",
    "cup": 240,
    "piece": 100,
    "container": 400,
    "can": 400,
    "bottle": 500,
    "package": 500,
    "box": 500,
    "unquantified": 10,
}

CATEGORY_DEFAULTS = {
    "grain": {"cup": 150, "piece": 50, "container": 400, "can": 330, "bottle": 350, "package": 500, "box": 500, "unquantified": 50},
    "noodle": {"cup": 100, "piece": 75, "container": 300, "can": 330, "bottle": 330, "package": 200, "box": 200, "unquantified": 75},
    "liquid": {"cup": 200, "piece": 200, "container": 500, "can": 330, "bottle": 500, "package": 250, "box": 1000, "unquantified": 30},
    "oil": {"cup": 210, "piece": 20, "container": 500, "can": 330, "bottle": 1000, "package": 500, "box": 500, "unquantified": 20},
    "spice": {"cup": 120, "piece": 5, "container": 50, "can": 50, "bottle": 50, "package": 10, "box": 100, "unquantified": 5},
    "herb": {"cup": 20, "piece": 2, "container": 50, "can": 30, "bottle": 30, "package": 50, "box": 60, "unquantified": 10},
    "wrapper": {"cup": 50, "piece": 10, "container": 200, "can": 50, "bottle": 50, "package": 300, "box": 200, "unquantified": 20},
    "powder": {"cup": 120, "piece": 10, "container": 300, "can": 330, "bottle": 250, "package": 400, "box": 450, "unquantified": 15},
    "produce_small": {"cup": 100, "piece": 5, "container": 150, "can": 330, "bottle": 250, "package": 150, "box": 200, "unquantified": 15},
    "produce_medium": {"cup": 150, "piece": 100, "container": 400, "can": 330, "bottle": 250, "package": 500, "box": 500, "unquantified": 100},
    "produce_large": {"cup": 150, "piece": 800, "container": 800, "can": 330, "bottle": 250, "package": 800, "box": 1000, "unquantified": 200},
    "meat": {"cup": 225, "piece": 100, "container": 300, "can": 100, "bottle": 350, "package": 300, "box": 500, "unquantified": 100},
    "sauce_condiment": {"cup": 240, "piece": 15, "container": 300, "can": 330, "bottle": 500, "package": 20, "box": 400, "unquantified": 15}
}

def load_json(path):
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)

def resolve_props(clean_key, ing_id, registry):
    props = registry.get(clean_key) or registry.get(str(ing_id))

    if not props:
        return DEFAULT_PROPS

    category = props.get("category")
    if category in CATEGORY_DEFAULTS:
        base = CATEGORY_DEFAULTS[category]
        merged = base.copy()
        merged.update({k: v for k, v in props.items() if k != "category"})
        return merged

    return props

def clean_list_string(val):
    """Converts "['a', 'b']" into a clean string "a, b"."""
    if isinstance(val, str) and val.startswith("[") and val.endswith("]"):
        try:
            actual_list = ast.literal_eval(val)
            return ", ".join([str(item) for item in actual_list])
        except (ValueError, SyntaxError):
            return val
    return val

def extract_nutrition_fields(nutritions_raw):
    """Flattens the recipe's precomputed per-serving macros (from the CSV's
    'nutritions' JSON column) into flat, Qdrant-filterable payload fields.
    Never raises — a malformed or missing nutrition blob just means that
    recipe won't match macro filters later, not an ingestion failure."""
    try:
        data = json.loads(nutritions_raw) if isinstance(nutritions_raw, str) else nutritions_raw
        per_serving = (data or {}).get("per_serving", {})
    except (json.JSONDecodeError, TypeError, ValueError):
        per_serving = {}

    return {
        "calories_kcal": per_serving.get("Calories (kcal)"),
        "protein_g": per_serving.get("Protein (g)"),
        "carbs_g": per_serving.get("Carbohydrates (g)"),
        "fat_g": per_serving.get("Fat (g)"),
    }

def parse_mapped_ingredients(val, recipe_title: str = ""):
    if not val or val == "[]":
        return []
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            return json.loads(val) if isinstance(val, str) else val
        except (json.JSONDecodeError, ValueError, TypeError):
            try:
                return json.loads(val.replace("'", '"'))
            except (json.JSONDecodeError, ValueError, TypeError):
                try:
                    return ast.literal_eval(val)
                except (ValueError, SyntaxError):
                    label = f" for recipe '{recipe_title}'" if recipe_title else ""
                    print(
                        f"--- INGEST WARNING: failed to parse mapped_ingredients{label} "
                        f"— check for malformed JSON ---"
                    )
                    return []
    return []


def load_new_recipe_documents(csv_path: str) -> List[Document]:
    """Ingestion parser tailored for recipes.csv schema."""
    df = pd.read_csv(csv_path).fillna("")
    docs = []

    for _, row in df.iterrows():
        page_content = (
            f"Recipe: {row['title']}. "
            f"Ingredients: {clean_list_string(row.get('ingredients', ''))}. "
            f"Instructions: {clean_list_string(row.get('directions', ''))}."
        )

        metadata = {
            "RecipeId": int(row["id"]),
            "RecipeName": str(row["title"]),
            "estimated_servings": row.get("estimated_servings", 1),
            "visibility": "public",
            "owner_id": None,
        }

        list_cols = ["ingredients", "directions", "ner", "dietary_restrictions"]
        for col in list_cols:
            val = row.get(col, "[]")
            try:
                metadata[col] = ast.literal_eval(val) if val else []
            except (ValueError, SyntaxError):
                # Match utils.parse_str's fallback instead of silently zeroing the list —
                # an empty list here while mapped_ingredients stays non-empty reintroduces
                # the exact index-mismatch bug from before, just at the ingestion boundary.
                metadata[col] = [
                    item.strip() for item in str(val).split(",") if item.strip()
                ]

        metadata["mapped_ingredients"] = parse_mapped_ingredients(
            row.get("mapped_ingredients", "[]"),
            recipe_title=str(row.get("title", "")),
        )

        metadata.update(extract_nutrition_fields(row.get("nutritions", "{}")))

        docs.append(Document(page_content=page_content, metadata=metadata))

    return docs


def load_ingredient_documents(csv_path: str) -> List[Document]:
    """Ingestion for ingredient collection using native pipeline functions."""
    df = pd.read_csv(csv_path).fillna("")
    docs = []
    
    # 1. Load the native caches
    registry = load_json(REGISTRY_FILE)
    id_map = load_json(ID_MAP_FILE)
    
    # Create a reverse lookup: ingredient ID -> NER key (e.g., 12345 -> "salt")
    # Ignore 0 since that is your ghost/unmapped index
    id_to_ner = {int(v): k for k, v in id_map.items() if v}
    
    for _, row in df.iterrows():
        TEXT_COLUMNS = {"Name", "Natural Name"}
        raw_name = str(row['Name'])
        natural_name = str(row.get('Natural Name', '')).strip()
        page_content = f"{raw_name}. Also known as: {natural_name}." if natural_name else raw_name
        metadata = row.to_dict()

        for col, val in list(metadata.items()):
            if col == "ID":
                metadata[col] = int(val)
            elif col == "dietary_tags":
                try:
                    metadata[col] = ast.literal_eval(str(val))
                except (ValueError, SyntaxError):
                    metadata[col] = []
            elif col in TEXT_COLUMNS:
                metadata[col] = str(val)
            else:
                try:
                    metadata[col] = float(val)
                except (ValueError, TypeError):
                    metadata[col] = 0.0

        # Normalize "Natural Name" -> "NaturalName" and place it directly after "Name",
        # regardless of where it originally sat in the CSV column order.
        natural_name_val = metadata.pop("Natural Name", None)
        if natural_name_val is not None:
            reordered = {}
            for key, value in metadata.items():
                reordered[key] = value
                if key == "Name":
                    reordered["NaturalName"] = natural_name_val
            if "NaturalName" not in reordered:
                reordered["NaturalName"] = natural_name_val
            metadata = reordered

        # --- 2. NATIVE MAPPING ---
        ing_id = metadata.get("ID")
        
        clean_key = id_to_ner.get(ing_id, "")
        
        unit_conversions = resolve_props(clean_key, ing_id, registry)

        cached_props = registry.get(clean_key) or registry.get(str(ing_id)) or {}
        unit_conversions["category"] = cached_props.get("category", "produce_medium")
        
        # 3. ATTACH TO PAYLOAD
        metadata["unit_conversions"] = unit_conversions
        aisle = str(metadata.get("aisle") or "").strip()
        metadata["aisle"] = aisle or aisle_for_mapped_id(ing_id)

        docs.append(Document(page_content=page_content, metadata=metadata))
        
    return docs


def load_ingredients_from_recipes(csv_path: str) -> List[Document]:
    """Build unique ingredient documents from mapped_ingredients in recipes.csv.

    Prefer load_ingredient_documents(ingredients.csv) for full nutrition metadata.
    """
    df = pd.read_csv(csv_path).fillna("")
    seen: dict[int, dict] = {}

    for _, row in df.iterrows():
        for item in parse_mapped_ingredients(row.get("mapped_ingredients", "[]")):
            if not isinstance(item, dict):
                continue
            mapped_id = item.get("mapped_id")
            if mapped_id is None:
                continue
            mapped_id = int(mapped_id)
            if mapped_id not in seen:
                aisle = str(item.get("aisle") or "").strip() or aisle_for_mapped_id(mapped_id)
                seen[mapped_id] = {
                    "Name": str(item.get("mapped_name", "")),
                    "aisle": aisle,
                }

    return [
        Document(
            page_content=info["Name"],
            metadata={
                "ID": mapped_id,
                "Name": info["Name"],
                "mapped_id": mapped_id,
                "aisle": info["aisle"],
            },
        )
        for mapped_id, info in seen.items()
    ]


def _parse_list_cell(val) -> list:
    if isinstance(val, list):
        return val
    if not val:
        return []
    text = str(val)
    try:
        parsed = ast.literal_eval(text) if text else []
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
        if parsed:
            return [str(parsed)]
        return []
    except (ValueError, SyntaxError):
        return [item.strip() for item in text.split(",") if item.strip()]


def load_recipe_translation_documents(csv_path: str) -> List[Document]:
    """Ingestion parser for recipe_translations.csv (id, locale, title, ingredients, directions)."""
    df = pd.read_csv(csv_path).fillna("")
    docs = []

    for _, row in df.iterrows():
        try:
            recipe_id = int(row["id"])
        except (TypeError, ValueError):
            continue
        locale = str(row.get("locale") or "").strip().lower()
        if not locale:
            continue
        title = str(row.get("title") or "")
        ingredients = _parse_list_cell(row.get("ingredients", "[]"))
        directions = _parse_list_cell(row.get("directions", "[]"))
        page_content = (
            f"Recipe: {title}. "
            f"Ingredients: {', '.join(ingredients)}. "
            f"Instructions: {' '.join(directions)}."
        )
        docs.append(
            Document(
                page_content=page_content,
                metadata={
                    "RecipeId": recipe_id,
                    "locale": locale,
                    "RecipeName": title,
                    "ingredients": ingredients,
                    "directions": directions,
                },
            )
        )

    return docs


def ingest_collection(
    collection_name: str,
    filename: Optional[Union[str, Path]] = None,
    doc_type: str = "recipe",
    docs: Optional[List[Document]] = None,
    batch_size: int = 16,
):
    """Ingest documents into Qdrant using hybrid search (dense + sparse)."""
    print(f"--- Starting: Ingesting {collection_name} ---")

    if docs is None:
        if filename is None:
            raise ValueError("filename is required when docs is not provided")
        csv_path = Path(filename)
        if doc_type == "recipe":
            docs = load_new_recipe_documents(csv_path)
            id_key = "RecipeId"
        elif doc_type == "ingredient":
            docs = load_ingredient_documents(csv_path)
            id_key = "ID"
        else:
            print(
                f"Invalid doc_type: {doc_type}. "
                "Ensure doc_type is either 'recipe' or 'ingredient'"
            )
            return
    else:
        id_key = "RecipeId" if doc_type == "recipe" else "ID"

    print(
        f"Loading embedding model ({INGREDIENT_EMBEDDING_MODEL_NAME}, "
        f"device={EMBEDDING_DEVICE})..."
    )
    model = get_embedding_model()

    print(f"Connecting to local Qdrant at {QDRANT_URL}...")
    qdrant_client = QdrantClient(url=QDRANT_URL)

    if qdrant_client.collection_exists(collection_name):
        print(f"Collection '{collection_name}' exists. Deleting it...")
        qdrant_client.delete_collection(collection_name)

    print(f"Creating collection '{collection_name}'...")
    qdrant_client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": models.VectorParams(size=1024, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=300),
    )

    qdrant_client.create_payload_index(collection_name, id_key, field_schema="integer")

    if doc_type == "recipe":
        print("Creating keyword index for RecipeName...")
        qdrant_client.create_payload_index(
            collection_name, "RecipeName",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )

        print("Creating keyword index for dietary_restrictions...")
        qdrant_client.create_payload_index(
            collection_name=collection_name,
            field_name="dietary_restrictions",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )

        print("Creating keyword index for visibility...")
        qdrant_client.create_payload_index(
            collection_name=collection_name,
            field_name="visibility",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        print("Creating integer index for owner_id...")
        qdrant_client.create_payload_index(
            collection_name=collection_name,
            field_name="owner_id",
            field_schema=models.PayloadSchemaType.INTEGER,
        )

        print("Creating TEXT index on ingredients (max_token_len=50)...")
        qdrant_client.create_payload_index(
            collection_name=collection_name,
            field_name="ingredients",
            field_schema=models.TextIndexParams(
                type="text",
                tokenizer=models.TokenizerType.WORD,
                lowercase=True,
                min_token_len=2,
                max_token_len=50,
            ),
        )
        print("--- TEXT INDEX SUCCESSFULLY CREATED! ---")

        print("Creating numeric range indexes for macro filtering...")
        for field in ["calories_kcal", "protein_g", "carbs_g", "fat_g"]:
            qdrant_client.create_payload_index(
                collection_name=collection_name,
                field_name=field,
                field_schema=models.PayloadSchemaType.FLOAT,
            )
        print("--- MACRO RANGE INDEXES CREATED ---")

    if doc_type == "ingredient":
        print("Creating keyword index for dietary_tags...")
        qdrant_client.create_payload_index(
            collection_name=collection_name,
            field_name="dietary_tags",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )

    print(f"Embedding and inserting {len(docs)} documents...")
    for i in tqdm(range(0, len(docs), batch_size), desc="Ingesting Batches"):
        batch_docs = docs[i : i + batch_size]
        texts = [doc.page_content for doc in batch_docs]

        embeddings = model.encode(
            texts, return_dense=True, return_sparse=True, return_colbert_vecs=False
        )

        dense_vecs = embeddings["dense_vecs"]
        lexical_weights = embeddings["lexical_weights"]

        points = []
        for j, doc in enumerate(batch_docs):
            sparse_indices = [int(k) for k in lexical_weights[j].keys()]
            sparse_values = [float(v) for v in lexical_weights[j].values()]

            payload = doc.metadata.copy()
            payload["page_content"] = doc.page_content

            point_id = int(doc.metadata.get(id_key))

            points.append(
                models.PointStruct(
                    id=point_id,
                    payload=payload,
                    vector={
                        "dense": dense_vecs[j].tolist(),
                        "sparse": models.SparseVector(
                            indices=sparse_indices, values=sparse_values
                        ),
                    },
                )
            )

        qdrant_client.upsert(collection_name=collection_name, points=points)

    print(f"--- SUCCESS: {collection_name} ingestion complete ---")


def ingest_ingredients(
    csv_path: Union[str, Path] = INGREDIENTS_CSV, batch_size: int = 16
):
    """Ingest ingredients.csv (full nutrition + dietary_tags) into Qdrant."""
    ingest_collection(
        INGREDIENT_COLLECTION_NAME,
        filename=csv_path,
        doc_type="ingredient",
        batch_size=batch_size,
    )


def ingest_ingredients_from_recipes(
    csv_path: Union[str, Path] = RECIPES_CSV, batch_size: int = 16
):
    """Ingest unique ingredients derived from recipes mapped_ingredients.

    Kept for fallback; prefer ingest_ingredients(INGREDIENTS_CSV).
    """
    docs = load_ingredients_from_recipes(csv_path)
    ingest_collection(
        INGREDIENT_COLLECTION_NAME,
        doc_type="ingredient",
        docs=docs,
        batch_size=batch_size,
    )


def ingest_recipe_translations(
    csv_path: Union[str, Path] = RECIPE_TRANSLATIONS_CSV,
    batch_size: int = 256,
):
    """Upsert catalog translations into Qdrant (lookup by RecipeId + locale).

    Payload-only: dummy 1-d vectors, no BGE-M3. Point id = RecipeId so the
    workflow can retrieve(ids=[recipe_id]) when a locale has one row per recipe.
    """
    csv_path = Path(csv_path)
    collection_name = RECIPE_TRANSLATION_COLLECTION_NAME
    print(f"--- Starting: Ingesting {collection_name} ---")

    if not csv_path.is_file():
        print(f"--- SKIP: translation CSV not found at {csv_path} ---")
        return

    docs = load_recipe_translation_documents(csv_path)
    if not docs:
        print(f"--- SKIP: no translation rows in {csv_path} ---")
        return

    print(f"Connecting to local Qdrant at {QDRANT_URL}...")
    qdrant_client = QdrantClient(url=QDRANT_URL)

    if qdrant_client.collection_exists(collection_name):
        print(f"Collection '{collection_name}' exists. Deleting it...")
        qdrant_client.delete_collection(collection_name)

    print(f"Creating lookup collection '{collection_name}'...")
    qdrant_client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(size=1, distance=models.Distance.COSINE),
    )
    qdrant_client.create_payload_index(
        collection_name, "RecipeId", field_schema="integer"
    )
    qdrant_client.create_payload_index(
        collection_name, "locale", field_schema=models.PayloadSchemaType.KEYWORD
    )

    dummy = [1.0]
    print(f"Inserting {len(docs)} translation documents...")
    for i in tqdm(range(0, len(docs), batch_size), desc="Translation Batches"):
        batch_docs = docs[i : i + batch_size]
        points = []
        for doc in batch_docs:
            payload = doc.metadata.copy()
            payload["page_content"] = doc.page_content
            points.append(
                models.PointStruct(
                    id=int(doc.metadata["RecipeId"]),
                    payload=payload,
                    vector=dummy,
                )
            )
        qdrant_client.upsert(collection_name=collection_name, points=points)

    print(f"--- SUCCESS: {collection_name} ingestion complete ---")


if __name__ == "__main__":
    ingest_collection(RECIPE_COLLECTION_NAME, RECIPES_CSV, doc_type="recipe")
    ingest_ingredients(INGREDIENTS_CSV)
    ingest_recipe_translations(RECIPE_TRANSLATIONS_CSV)