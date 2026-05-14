from typing import Optional, Dict, Any, Literal, List
from langchain_core.tools import tool
from qdrant_client.http import models as qdrant_models
import fractions
from .models import (
    embedding_model,
    qdrant_client,
)
from config import INGREDIENT_COLLECTION_NAME, RECIPE_COLLECTION_NAME
from .state import STRICT_DIETS

def parse_quantity(quantity_str: str) -> float:
    """Converts recipe strings like '1 1/2' or '1/4' into floats."""
    try:
        return float(sum(fractions.Fraction(s) for s in quantity_str.split()))
    except (ValueError, ZeroDivisionError):
        return 1.0
    
@tool
def suggest_recipe(
    query: str,
    beverage: Optional[Literal["Beverage"]] = None,  
    diet: Optional[STRICT_DIETS] = None,
    k: int = 10
):
    """
    Search for recipes based on a theme, meal type, or cuisine using Hybrid Search.
    You can also apply filters for category or maximum cooking time.
    """
    must_conditions = []
    not_condition = []
    search_query = query if query else "Delicious recipe"

    # --- 1. ADD FILTERS ---
    if beverage:
        must_conditions.append(
            qdrant_models.FieldCondition(
                key="dietary_restrictions",
                match=qdrant_models.MatchValue(value=beverage)
            )
        )
    
    if diet:
        if diet == "Non-Alcoholic":
            not_condition.append(
            qdrant_models.FieldCondition(
                key="dietary_restrictions",
                match=qdrant_models.MatchValue(value="Alcoholic")
            )
        )
        else:
            must_conditions.append(
            qdrant_models.FieldCondition(
                key="dietary_restrictions",
                match=qdrant_models.MatchValue(value=diet)
            )
        )
        
    qdrant_filter = qdrant_models.Filter(
        must=must_conditions if must_conditions else None,
        must_not=not_condition if not_condition else None
    )
    
    search_params = qdrant_models.SearchParams(
        hnsw_ef=128,
        exact=False
    )

    # --- 2. EMBED THE QUERY INTO HYBRID VECTORS ---
    encoded_query = embedding_model.encode(
        [search_query],
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False
        )
    
    dense_query = encoded_query['dense_vecs'][0].tolist()
    sparse_weights = encoded_query['lexical_weights'][0]
    
    sparse_query = qdrant_models.SparseVector(
        indices=[int(idx) for idx in sparse_weights.keys()],
        values=[float(val) for val in sparse_weights.values()]
    )

    # --- 3. EXECUTE QDRANT RRF ---
    search_results = qdrant_client.query_points(
        collection_name=RECIPE_COLLECTION_NAME,
        prefetch=[
            qdrant_models.Prefetch(
                query=dense_query,
                using="dense",
                limit=k,
                filter=qdrant_filter,
                params=search_params
            ),
            qdrant_models.Prefetch(
                query=sparse_query,
                using="sparse",
                limit=k,
                filter=qdrant_filter,
            )
        ],
        query=qdrant_models.FusionQuery(fusion=qdrant_models.Fusion.RRF),
        limit=k
    )
    
    # --- 4. FORMAT RESULTS ---
    formatted_results = []
    for point in search_results.points:
        p = point.payload
        formatted_results.append({
            **p,
            "servings": p.get("estimated_servings", 1),
            "content": p.get("page_content", ""),
            "relevance_score": point.score
        })

    if not formatted_results:
        print("No results found in first stage. Skipping reranking.")
        return []
    
    # --- 5. RERANKING STAGE ---
    # docs_text = [doc["content"] for doc in formatted_results]
    # reranked_scores = list(reranker.rerank(search_query, docs_text))
        
    # for i, doc in enumerate(formatted_results):
    #     doc["rerank_score"] = float(reranked_scores[i])
            
    # formatted_results.sort(key=lambda x: x["rerank_score"], reverse=True)
    
    print("\n".join([str(res["Recipe Name"]) for res in formatted_results if "Recipe Name" in res]))

    return formatted_results

@tool
def modify_recipe(query: str, k: int = 20):
    """
    Extract the specific name of the ingredient the user wants to ADD or SUBSTITUTE. 
    This tool retrieves technical ingredient records for nutritional mapping. 
    Do not include the ingredient being replaced in the query string.
    """
    print(f"--- TOOL CALLED: modify_recipe | Query: {query} ---")
    
    # 1. Encode the query into a dense vector
    encoded_query = embedding_model.encode([query], return_dense=True)
    dense_vector = encoded_query['dense_vecs'][0].tolist()
    
    # 2. Search Qdrant directly using the named vector "dense"
    search_results = qdrant_client.search(
        collection_name=INGREDIENT_COLLECTION_NAME,
        query_vector=("dense", dense_vector),
        limit=k
    )
    
    # 3. Format the results cleanly for the LLM
    formatted_results = []
    for point in search_results:
        payload = point.payload if point.payload else {}
        formatted_results.append({
            "name": payload.get("Name", "Unknown Ingredient"),
            "metadata": payload,
            "relevance_score": point.score
        })
        
    return formatted_results

@tool
def fetch_ingredient_by_id(id: int) -> Dict[str, Any]:
    """
    Fetch exact ingredient details and nutritional information 
    from the database using its unique integer ID.
    """
    
    records, next_page = qdrant_client.scroll(
        collection_name=INGREDIENT_COLLECTION_NAME,
        scroll_filter=qdrant_models.Filter(
            must=[
                qdrant_models.FieldCondition(
                    key="ID", 
                    match=qdrant_models.MatchValue(value=id)
                )
            ]
        ),
        limit=1
    )
    
    if not records:
        print(f"Warning: No ingredient found for ID {id}")
        return {"error": f"Ingredient {id} not found."}
        
    doc = records[0]
    
    payload = doc.payload if doc.payload else {}
    
    name = payload.get("Name", "Unknown Ingredient")

    print(f"--- TOOL CALLED: fetch_ingredient_by_id | ID: {id} | Name: {name} ---")

    return {
        "name": payload.get("Name", name), 
        "metadata": payload 
    }

@tool
def search_ingredients(queries: List[str], diet: Optional[STRICT_DIETS] = None, k: int = 5):
    """
    Search the ingredients database for MULTIPLE ingredients in a single network call,
    optionally filtering by dietary restrictions.
    """
    print(f"--- TOOL CALLED: search_ingredients | Queries: {queries} | Diet: {diet} ---")
    
    if not queries:
        return []

    # 1. Build the Qdrant Filter if a diet is specified
    qdrant_filter = None
    if diet:
        qdrant_filter = qdrant_models.Filter(
            must=[
                qdrant_models.FieldCondition(
                    key="dietary_tags", # <--- Matches the metadata key you added in map.py
                    match=qdrant_models.MatchValue(value=diet)
                )
            ]
        )

    # 2. Embed ALL queries at the exact same time
    encoded_queries = embedding_model.encode(queries, return_dense=True)
    dense_vectors = encoded_queries['dense_vecs']
    
    # 3. Build the batch request payload using QueryRequest, injecting the filter
    query_requests = []
    for vec in dense_vectors:
        query_requests.append(
            qdrant_models.QueryRequest(
                query=vec.tolist(),
                using="dense",
                limit=k,
                filter=qdrant_filter, # <--- Apply the filter here!
                with_payload=True
            )
        )
        
    batch_results = qdrant_client.query_batch_points(
        collection_name=INGREDIENT_COLLECTION_NAME,
        requests=query_requests
    )
    
    # 4. Format the nested results
    formatted_batch = []
    for response in batch_results:
        formatted_single = []
        for point in response.points:
            payload = point.payload if point.payload else {}
            formatted_single.append({
                "name": payload.get("Name", "Unknown Ingredient"),
                "metadata": payload,
                "relevance_score": point.score
            })
        formatted_batch.append(formatted_single)
        
    return formatted_batch

@tool
def calculate_ingredient_nutrition(base_metadata: Dict[str, Any], weight_in_grams: float) -> Dict[str, float]:
    """
    Calculates the total nutritional value of an ingredient based on its weight in grams.
    Provide the raw metadata dictionary from the ingredient database and the target weight.
    """
    ingredient_name = base_metadata.get("Name", "Unknown Ingredient")
    
    print(f"--- TOOL CALLED: calculate_ingredient_nutrition | Name: {ingredient_name} | Weight: {weight_in_grams}g ---")
    
    multiplier = weight_in_grams / 100.0
    
    calculated_nutrition = {}
    
    ignore_keys = {"ID", "Name", "mapped_id"}
    
    for key, value in base_metadata.items():
        if key in ignore_keys:
            continue
            
        try:
            calculated_value = float(value) * multiplier
            calculated_nutrition[key] = round(calculated_value, 2)
        except (ValueError, TypeError):
            continue
            
    return calculated_nutrition