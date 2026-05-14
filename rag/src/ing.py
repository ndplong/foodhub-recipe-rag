import pandas as pd
import ast
import json
from typing import List
from pathlib import Path
from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.http import models
from FlagEmbedding import BGEM3FlagModel
from tqdm import tqdm
from config import (
    RECIPES_CSV,
    INGREDIENT_EMBEDDING_MODEL_NAME,
    QDRANT_URL,
    RECIPE_COLLECTION_NAME,
)

def clean_list_string(val):
    """Converts "['a', 'b']" into a clean string "a, b"."""
    if isinstance(val, str) and val.startswith('[') and val.endswith(']'):
        try:
            actual_list = ast.literal_eval(val)
            return ", ".join([str(item) for item in actual_list])
        except (ValueError, SyntaxError):
            return val
    return val

def load_new_recipe_documents(csv_path: str) -> List[Document]:
    """Ingestion parser tailored for the new CSV schema with complex metadata."""
    df = pd.read_csv(csv_path).fillna("")
    docs = []
    
    for _, row in df.iterrows():
        page_content = (
            f"Recipe: {row['title']}. "
            f"Ingredients: {clean_list_string(row.get('ingredients', ''))}. "
            f"Instructions: {clean_list_string(row.get('directions', ''))}."
        )
        
        # 2. Build the metadata payload
        metadata = {
            "RecipeId": int(row['id']),
            "Recipe Name": str(row['title']),
            "Estimated Servings": row.get('estimated_servings', 0)
        }
        
        # 3. Handle Standard List Columns (ingredients, directions, ner, dietary_restrictions)
        # These are usually stored as "['a', 'b']" in CSVs
        list_cols = ['ingredients', 'directions', 'ner', 'dietary_restrictions']
        for col in list_cols:
            val = row.get(col, "[]")
            try:
                # ast.literal_eval is safer for Python-style lists like in your CSV
                metadata[col] = ast.literal_eval(val) if val else []
            except (ValueError, SyntaxError):
                metadata[col] = []

        # 4. Handle Nested JSON Columns (mapped_ingredients)
        # This contains dictionaries. json.loads is usually better if it's strict JSON
        mapped_val = row.get('mapped_ingredients', "[]")
        try:
            # Try json.loads first, fallback to ast.literal_eval
            if isinstance(mapped_val, str):
                metadata['mapped_ingredients'] = json.loads(mapped_val.replace("'", '"'))
            else:
                metadata['mapped_ingredients'] = mapped_val
        except (json.JSONDecodeError, ValueError):
            try:
                metadata['mapped_ingredients'] = ast.literal_eval(mapped_val)
            except:
                metadata['mapped_ingredients'] = []

        docs.append(Document(page_content=page_content, metadata=metadata))
        
    return docs

def load_ingredient_documents(csv_path: str) -> List[Document]:
    """Ingestion for ingredient collection."""
    df = pd.read_csv(csv_path).fillna("")
    docs = []
    
    for _, row in df.iterrows():
        page_content = str(row['Name'])
        metadata = row.to_dict()
        
        for col, val in metadata.items():
            if col == 'ID':
                metadata[col] = int(val)
            elif col != 'Name':
                try:
                    metadata[col] = float(val)
                except ValueError:
                    metadata[col] = 0.0
                    
        docs.append(Document(page_content=page_content, metadata=metadata))
        
    return docs

def ingest_collection(collection_name: str, filename: str, doc_type: str, batch_size: int = 16):
    """Orchestrates the ingestion to the local Qdrant container using Hybrid Search (Dense + Sparse)."""
    print(f"--- Starting: Ingesting {collection_name} ---")
    csv_path = Path(filename)

    if doc_type == "recipe":
        docs = load_new_recipe_documents(csv_path)
        id_key = "RecipeId"
    elif doc_type == "ingredient":
        docs = load_ingredient_documents(csv_path)
        id_key = "ID"
    else:
        print(f"Invalid doc_type: {doc_type}. Ensure doc_type is either 'recipe' or 'ingredient'")
        return
    
    print("Loading BGE-M3 embedding model...")
    model = BGEM3FlagModel(INGREDIENT_EMBEDDING_MODEL_NAME, use_fp16=True, device='cuda')
    
    print(f"Connecting to local Qdrant at {QDRANT_URL}...")
    qdrant_client = QdrantClient(url=QDRANT_URL)

    if qdrant_client.collection_exists(collection_name):
        print(f"Collection '{collection_name}' exists. Deleting it...")
        qdrant_client.delete_collection(collection_name)

    print(f"Creating collection '{collection_name}'...")
    qdrant_client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": models.VectorParams(
                size=1024, 
                distance=models.Distance.COSINE
            )
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(
                modifier=models.Modifier.IDF
            )
        },
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=300)
    )

    # Dynamically create the payload index based on whether we are loading recipes or ingredients
    qdrant_client.create_payload_index(collection_name, id_key, field_schema="integer")

    if doc_type == "recipe":
        print("Creating keyword index for dietary_restrictions...")
        qdrant_client.create_payload_index(
            collection_name=collection_name,
            field_name="dietary_restrictions",
            field_schema=models.PayloadSchemaType.KEYWORD
        )

    print(f"Embedding and inserting {len(docs)} documents... (This will take a little bit!)")
    
    for i in tqdm(range(0, len(docs), batch_size), desc="Ingesting Batches"):
        batch_docs = docs[i:i+batch_size]
        texts = [doc.page_content for doc in batch_docs]
        
        # Generate both Dense and Sparse embeddings
        embeddings = model.encode(texts, return_dense=True, return_sparse=True, return_colbert_vecs=False)
        
        dense_vecs = embeddings['dense_vecs']
        lexical_weights = embeddings['lexical_weights']
        
        points = []
        for j, doc in enumerate(batch_docs):
            sparse_indices = [int(k) for k in lexical_weights[j].keys()]
            sparse_values = [float(v) for v in lexical_weights[j].values()]
            
            payload = doc.metadata.copy()
            payload["page_content"] = doc.page_content
            
            # Safely grab the correct ID dynamically 
            point_id = int(doc.metadata.get(id_key))

            points.append(models.PointStruct(
                id=point_id,
                payload=payload,
                vector={
                    "dense": dense_vecs[j].tolist(),
                    "sparse": models.SparseVector(
                        indices=sparse_indices,
                        values=sparse_values
                    )
                }
            ))
            
        qdrant_client.upsert(
            collection_name=collection_name,
            points=points
        )

    print(f"--- SUCCESS: {collection_name} ingestion complete ---")

if __name__ == "__main__":
    ingest_collection(RECIPE_COLLECTION_NAME, RECIPES_CSV, doc_type="recipe")