import ast
import json
from pathlib import Path
from typing import List, Optional, Union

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
    RECIPES_CSV,
)
from rag.components.embeddings import get_embedding_model


def clean_list_string(val):
    """Converts "['a', 'b']" into a clean string "a, b"."""
    if isinstance(val, str) and val.startswith("[") and val.endswith("]"):
        try:
            actual_list = ast.literal_eval(val)
            return ", ".join([str(item) for item in actual_list])
        except (ValueError, SyntaxError):
            return val
    return val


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
            "Recipe Name": str(row["title"]),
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

        docs.append(Document(page_content=page_content, metadata=metadata))

    return docs


def load_ingredient_documents(csv_path: Union[str, Path]) -> List[Document]:
    """Ingestion for the ingredients collection from ingredients.csv."""
    df = pd.read_csv(csv_path).fillna("")
    docs = []
    text_columns = {"Name", "Natural Name"}

    for _, row in df.iterrows():
        page_content = str(row["Name"])
        metadata = row.to_dict()

        for col, val in metadata.items():
            if col == "ID":
                metadata[col] = int(val)
            elif col == "dietary_tags":
                try:
                    metadata[col] = ast.literal_eval(str(val))
                except (ValueError, SyntaxError):
                    metadata[col] = []
            elif col in text_columns:
                metadata[col] = str(val)
            else:
                try:
                    metadata[col] = float(val)
                except (ValueError, TypeError):
                    metadata[col] = 0.0

        docs.append(Document(page_content=page_content, metadata=metadata))

    return docs


def load_ingredients_from_recipes(csv_path: str) -> List[Document]:
    """Build unique ingredient documents from mapped_ingredients in recipes.csv.

    Prefer load_ingredient_documents(ingredients.csv) for full nutrition metadata.
    """
    df = pd.read_csv(csv_path).fillna("")
    seen: dict[int, str] = {}

    for _, row in df.iterrows():
        for item in parse_mapped_ingredients(row.get("mapped_ingredients", "[]")):
            if not isinstance(item, dict):
                continue
            mapped_id = item.get("mapped_id")
            if mapped_id is None:
                continue
            mapped_id = int(mapped_id)
            if mapped_id not in seen:
                seen[mapped_id] = str(item.get("mapped_name", ""))

    return [
        Document(
            page_content=name,
            metadata={"ID": mapped_id, "Name": name, "mapped_id": mapped_id},
        )
        for mapped_id, name in seen.items()
    ]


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


if __name__ == "__main__":
    ingest_collection(RECIPE_COLLECTION_NAME, RECIPES_CSV, doc_type="recipe")
    ingest_ingredients(INGREDIENTS_CSV)
