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
from rag.recipe_sync import visibility_filter
from rag.components.personalize import CANDIDATE_POOL, has_behavior, personalize_rerank
from functools import lru_cache

_NEGATIVE_DIET_TAGS = {"Non-Alcoholic": "Alcoholic"}

def _diet_conditions(diets, field_key: str):
    """Build (must, must_not) FieldCondition lists for one or more diets against
    the given payload key ('dietary_restrictions' on recipes, 'dietary_tags' on
    ingredients). Non-Alcoholic excludes the Alcoholic tag rather than requiring
    a 'Non-Alcoholic' tag that may not exist on every compliant item."""
    must, must_not = [], []
    for d in (diets or []):
        if not d or d == "None":
            continue
        if d in _NEGATIVE_DIET_TAGS:
            must_not.append(qdrant_models.FieldCondition(
                key=field_key, match=qdrant_models.MatchValue(value=_NEGATIVE_DIET_TAGS[d])
            ))
        else:
            must.append(qdrant_models.FieldCondition(
                key=field_key, match=qdrant_models.MatchValue(value=d)
            ))
    return must, must_not

def parse_quantity(quantity_str: str) -> float:
    """Converts recipe strings like '1 1/2' or '1/4' into floats."""
    try:
        return float(sum(fractions.Fraction(s) for s in quantity_str.split()))
    except (ValueError, ZeroDivisionError):
        return 1.0

@lru_cache(maxsize=256)
def _encode_query(text: str):
    return embedding_model.encode([text], return_dense=True, return_sparse=True, return_colbert_vecs=False)


def _encode_queries(texts: list[str]):
    if not texts:
        return {"dense_vecs": [], "lexical_weights": []}
    return embedding_model.encode(texts, return_dense=True, return_sparse=True, return_colbert_vecs=False)


def _recipe_query_text(search_query: str, search_type: str) -> str:
    if search_type == "ingredients":
        return f"Recipe containing the following ingredients: {search_query}"
    return f"Recipe for {search_query}"


def _sparse_vector(weights: dict) -> qdrant_models.SparseVector:
    return qdrant_models.SparseVector(
        indices=[int(idx) for idx in weights.keys()],
        values=[float(val) for val in weights.values()],
    )


def _format_scored_point(point) -> dict:
    payload = point.payload or {}
    recipe_id = payload.get("RecipeId") or payload.get("recipe_id") or point.id
    return {
        **payload,
        "recipe_id": str(recipe_id),
        "servings": payload.get("estimated_servings", 1),
        "content": payload.get("page_content", ""),
        "relevance_score": point.score,
    }


def _recipe_filter(
    *,
    beverage=None,
    diets=None,
    excluded_ingredients=None,
    past_suggestions=None,
    exclude_recipe_ids=None,
    target_calories_max=None,
    target_protein_min=None,
    target_carbs_max=None,
    target_fat_max=None,
    user_id=None,
    restrict_ids=None,
):
    must_conditions = []
    not_condition = []
    if beverage:
        must_conditions.append(
            qdrant_models.FieldCondition(
                key="dietary_restrictions",
                match=qdrant_models.MatchValue(value=beverage),
            )
        )
    if diets:
        diet_must, diet_not = _diet_conditions(diets, "dietary_restrictions")
        must_conditions.extend(diet_must)
        not_condition.extend(diet_not)
    for term in excluded_ingredients or []:
        for variant in _term_variants(term):
            not_condition.append(
                qdrant_models.FieldCondition(
                    key="ingredients",
                    match=qdrant_models.MatchText(text=variant),
                )
            )
    for title in past_suggestions or []:
        not_condition.append(
            qdrant_models.FieldCondition(
                key="RecipeName",
                match=qdrant_models.MatchValue(value=title),
            )
        )
    if exclude_recipe_ids:
        ids = [int(rid) for rid in exclude_recipe_ids]
        not_condition.append(
            qdrant_models.FieldCondition(
                key="RecipeId",
                match=qdrant_models.MatchAny(any=ids),
            )
        )
    if target_calories_max is not None:
        must_conditions.append(
            qdrant_models.FieldCondition(
                key="calories_kcal",
                range=qdrant_models.Range(lte=target_calories_max),
            )
        )
    if target_protein_min is not None:
        must_conditions.append(
            qdrant_models.FieldCondition(
                key="protein_g",
                range=qdrant_models.Range(gte=target_protein_min),
            )
        )
    if target_carbs_max is not None:
        must_conditions.append(
            qdrant_models.FieldCondition(
                key="carbs_g",
                range=qdrant_models.Range(lte=target_carbs_max),
            )
        )
    if target_fat_max is not None:
        must_conditions.append(
            qdrant_models.FieldCondition(
                key="fat_g",
                range=qdrant_models.Range(lte=target_fat_max),
            )
        )
    point_ids = []
    for raw in restrict_ids or []:
        try:
            point_ids.append(int(raw))
        except (TypeError, ValueError):
            continue
    if point_ids:
        must_conditions.append(qdrant_models.HasIdCondition(has_id=point_ids))
    vis_filter = visibility_filter(user_id)
    if must_conditions or not_condition:
        qdrant_filter = qdrant_models.Filter(
            must=[vis_filter, *must_conditions] if must_conditions else [vis_filter],
            must_not=not_condition or None,
        )
    else:
        qdrant_filter = vis_filter
    return qdrant_filter, point_ids


def search_recipes_batch(
    search_queries: list[str],
    search_type: Literal["title", "ingredients"] = "title",
    beverage: Optional[Literal["Beverage"]] = None,
    diets: Optional[List[STRICT_DIETS]] = None,
    excluded_ingredients: Optional[List[str]] = None,
    past_suggestions: Optional[List[str]] = None,
    exclude_recipe_ids: Optional[List[int]] = None,
    target_calories_max: Optional[float] = None,
    target_protein_min: Optional[float] = None,
    target_carbs_max: Optional[float] = None,
    target_fat_max: Optional[float] = None,
    user_id: Optional[int] = None,
    k: int = 10,
    restrict_ids: Optional[List[int]] = None,
) -> list[list[dict]]:
    """Embed every query in one call, then run those Qdrant searches as one batch."""
    queries = [str(query) for query in search_queries if str(query or "").strip()]
    if not queries:
        return []
    qdrant_filter, point_ids = _recipe_filter(
        beverage=beverage,
        diets=diets,
        excluded_ingredients=excluded_ingredients,
        past_suggestions=past_suggestions,
        exclude_recipe_ids=exclude_recipe_ids,
        target_calories_max=target_calories_max,
        target_protein_min=target_protein_min,
        target_carbs_max=target_carbs_max,
        target_fat_max=target_fat_max,
        user_id=user_id,
        restrict_ids=restrict_ids,
    )
    pool = max(len(point_ids), k) if point_ids else max(CANDIDATE_POOL, k)
    prefetch_limit = max(k * 4, pool) if search_type == "ingredients" else pool
    search_params = qdrant_models.SearchParams(hnsw_ef=256, exact=False)
    encoded = _encode_queries([_recipe_query_text(query, search_type) for query in queries])
    requests = []
    for index, _query in enumerate(queries):
        requests.append(
            qdrant_models.QueryRequest(
                prefetch=[
                    qdrant_models.Prefetch(
                        query=encoded["dense_vecs"][index].tolist(),
                        using="dense",
                        limit=prefetch_limit,
                        filter=qdrant_filter,
                        params=search_params,
                    ),
                    qdrant_models.Prefetch(
                        query=_sparse_vector(encoded["lexical_weights"][index]),
                        using="sparse",
                        limit=prefetch_limit,
                        filter=qdrant_filter,
                    ),
                ],
                query=qdrant_models.FusionQuery(fusion=qdrant_models.Fusion.RRF),
                limit=pool,
                with_payload=True,
            )
        )
    responses = qdrant_client.query_batch_points(
        collection_name=RECIPE_COLLECTION_NAME,
        requests=requests,
    )
    grouped: list[list[dict]] = []
    for response in responses:
        points = getattr(response, "points", None) or []
        grouped.append([_format_scored_point(point) for point in points])
    return grouped


def _term_variants(term: str) -> list:
    """The text index has no stemmer, so exclude singular and plural forms of the last word."""
    t = (term or "").strip().lower()
    if not t:
        return []
    *head, last = t.split()
    forms = {last}
    if last.endswith("ies") and len(last) > 4:
        forms.add(last[:-3] + "y")
    elif last.endswith("es") and len(last) > 3:
        forms.update({last[:-2], last[:-1]})
    elif last.endswith("s") and len(last) > 3:
        forms.add(last[:-1])
    else:
        forms.update({last + "s", last + "es"})
        if last.endswith("y") and len(last) > 2 and last[-2] not in "aeiou":
            forms.add(last[:-1] + "ies")
    return [" ".join(head + [f]) for f in sorted(forms)]

@tool
def suggest_recipe(
    search_query: str,
    search_type: Literal["title", "ingredients"] = "title",
    beverage: Optional[Literal["Beverage"]] = None,  
    diets: Optional[List[STRICT_DIETS]] = None,
    excluded_ingredients: Optional[List[str]] = None,
    past_suggestions: Optional[List[str]] = None,
    exclude_recipe_ids: Optional[List[int]] = None,
    target_calories_max: Optional[float] = None,
    target_protein_min: Optional[float] = None,
    target_carbs_max: Optional[float] = None,
    target_fat_max: Optional[float] = None,
    user_id: Optional[int] = None,
    preferred_terms: Optional[List[str]] = None,
    disliked_ingredients: Optional[List[str]] = None,
    behavioral_preferences: Optional[Dict[str, Any]] = None,
    k: int = 10,
    rerank: bool = True,
    restrict_ids: Optional[List[int]] = None,
):
    """
    Search for recipes based on a theme, meal type, or cuisine using Hybrid Search.
    You can also apply filters for category, nutritional targets, or visibility.
    """
    q = (search_query or "").strip().lower()
    visible_past = []
    for title in past_suggestions or []:
        t = title.lower()
        asked_by_name = search_type == "title" and q and (
            t == q or (len(t.split()) >= 2 and t in q)
        )
        if not asked_by_name:
            visible_past.append(title)

    found = search_recipes_batch(
        [search_query],
        search_type=search_type,
        beverage=beverage,
        diets=diets,
        excluded_ingredients=excluded_ingredients,
        past_suggestions=visible_past,
        exclude_recipe_ids=exclude_recipe_ids,
        target_calories_max=target_calories_max,
        target_protein_min=target_protein_min,
        target_carbs_max=target_carbs_max,
        target_fat_max=target_fat_max,
        user_id=user_id,
        k=k,
        restrict_ids=restrict_ids,
    )
    formatted_results = found[0] if found else []
    personalize = rerank and not restrict_ids and bool(
        preferred_terms or disliked_ingredients or has_behavior(behavioral_preferences)
    )

    if not formatted_results:
        print("No results found in first stage. Skipping reranking.")
        return []

    if personalize:
        formatted_results = personalize_rerank(
            formatted_results,
            preferred_terms,
            disliked_ingredients,
            behavioral_preferences,
        )
    formatted_results = formatted_results[:k]
    
    print("\n".join([str(res["RecipeName"]) for res in formatted_results if "RecipeName" in res]))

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
def search_ingredient_keyword(keyword: str, diets: Optional[List[STRICT_DIETS]] = None, k: int = 5):
    """
    Use this tool when you need a SPECIFIC ingredient by name (e.g., 'Chicken Breast', 'Garlic Powder').
    It uses exact keyword matching to find the precise item in the database.
    """
    print(f"--- TOOL CALLED: search_ingredient_keyword | Query: {keyword} ---")

    must_conditions, not_conditions = _diet_conditions(diets, "dietary_tags")

    encoded = embedding_model.encode([keyword], return_dense=False, return_sparse=True)
    sparse_weights = encoded['lexical_weights'][0]

    sparse_query = qdrant_models.SparseVector(
        indices=[int(idx) for idx in sparse_weights.keys()],
        values=[float(val) for val in sparse_weights.values()]
    )

    qdrant_filter = None
    if must_conditions or not_conditions:
        qdrant_filter = qdrant_models.Filter(
            must=must_conditions or None,
            must_not=not_conditions or None,
        )

    search_results = qdrant_client.query_points(
        collection_name=INGREDIENT_COLLECTION_NAME,
        query=sparse_query,
        query_filter=qdrant_filter,
        using="sparse",
        limit=k
    )

    formatted_results = []
    for point in search_results.points:
        payload = point.payload if point.payload else {}
        formatted_results.append({
            "name": payload.get("Name", "Unknown Ingredient"),
            "metadata": payload,
            "relevance_score": point.score
        })

    return formatted_results

@tool
def search_ingredient_substitute(query: str, diets: Optional[List[STRICT_DIETS]] = None, k: int = 5):
    """
    Use this tool when you need a CONCEPTUAL SUBSTITUTE to fix a recipe's macros or match a diet
    (e.g., 'vegan alternative to butter', 'low carb thickener', 'high protein meat').
    It uses semantic search to find ingredients that serve similar culinary purposes.
    """
    print(f"--- TOOL CALLED: search_ingredient_substitute | Query: {query} ---")

    must_conditions, not_conditions = _diet_conditions(diets, "dietary_tags")

    encoded_query = embedding_model.encode([query], return_dense=True)
    dense_vector = encoded_query['dense_vecs'][0].tolist()

    qdrant_filter = None
    if must_conditions or not_conditions:
        qdrant_filter = qdrant_models.Filter(
            must=must_conditions or None,
            must_not=not_conditions or None,
        )

    search_results = qdrant_client.query_points(
        collection_name=INGREDIENT_COLLECTION_NAME,
        query=dense_vector,
        query_filter=qdrant_filter,
        using="dense",
        limit=k
    )

    formatted_results = []
    for point in search_results.points:
        payload = point.payload if point.payload else {}
        formatted_results.append({
            "name": payload.get("Name", "Unknown Ingredient"),
            "metadata": payload,
            "relevance_score": point.score
        })

    return formatted_results

@tool
def search_ingredient_hybrid(query: str, diets: Optional[List[STRICT_DIETS]] = None, k: int = 5):
    """
    Use this tool as a fallback when you're unsure whether an exact keyword match
    or a semantic/conceptual match is more appropriate. Combines both sparse
    (keyword) and dense (semantic) search using Reciprocal Rank Fusion, giving
    the best of both approaches in a single ranked result set.
    """
    print(f"--- TOOL CALLED: search_ingredient_hybrid | Query: {query} ---")

    must_conditions, not_conditions = _diet_conditions(diets, "dietary_tags")

    encoded_query = embedding_model.encode(
        [query], return_dense=True, return_sparse=True, return_colbert_vecs=False
    )
    dense_vector = encoded_query['dense_vecs'][0].tolist()
    sparse_weights = encoded_query['lexical_weights'][0]

    sparse_query = qdrant_models.SparseVector(
        indices=[int(idx) for idx in sparse_weights.keys()],
        values=[float(val) for val in sparse_weights.values()]
    )

    qdrant_filter = None
    if must_conditions or not_conditions:
        qdrant_filter = qdrant_models.Filter(
            must=must_conditions or None,
            must_not=not_conditions or None,
        )

    search_results = qdrant_client.query_points(
        collection_name=INGREDIENT_COLLECTION_NAME,
        prefetch=[
            qdrant_models.Prefetch(query=dense_vector, using="dense", limit=k * 2),
            qdrant_models.Prefetch(query=sparse_query, using="sparse", limit=k * 2),
        ],
        query_filter=qdrant_filter,
        query=qdrant_models.FusionQuery(fusion=qdrant_models.Fusion.RRF),
        limit=k,
    )

    formatted_results = []
    for point in search_results.points:
        payload = point.payload if point.payload else {}
        formatted_results.append({
            "name": payload.get("Name", "Unknown Ingredient"),
            "metadata": payload,
            "relevance_score": point.score
        })

    return formatted_results

@tool
def search_ingredient_hybrid_batch(
    queries: List[str],
    diets: Optional[List[STRICT_DIETS]] = None,
    k: int = 7,
    exclude_ids: Optional[List[Optional[Any]]] = None,  # each entry: None, an int, or a list of ints
):
    """
    Batched version of search_ingredient_hybrid. Accepts multiple ingredient queries at once,
    encodes them in a single embedding call, and issues one Qdrant round-trip for all of them
    instead of one call per query. Returns a list of result-lists, in the same order as `queries`.
    Use this instead of calling search_ingredient_hybrid in a loop when you have several
    ingredient lookups to perform in the same turn.
    """
    if not queries:
        return []

    print(f"--- TOOL CALLED: search_ingredient_hybrid_batch | {len(queries)} queries ---")

    if exclude_ids is not None and len(exclude_ids) != len(queries):
        print("--- WARNING: exclude_ids length mismatch, ignoring exclusions for this call ---")
        exclude_ids = None

    must_conditions_base, not_conditions_base = _diet_conditions(diets, "dietary_tags")

    encoded = embedding_model.encode(queries, return_dense=True, return_sparse=True, return_colbert_vecs=False)

    requests = []
    for i in range(len(queries)):
        dense_vector = encoded['dense_vecs'][i].tolist()
        sparse_weights = encoded['lexical_weights'][i]
        sparse_query = qdrant_models.SparseVector(
            indices=[int(idx) for idx in sparse_weights.keys()],
            values=[float(val) for val in sparse_weights.values()]
        )

        must_not_conditions = list(not_conditions_base)
        exclude_entry = exclude_ids[i] if exclude_ids else None
        if exclude_entry is not None:
            raw_ids = exclude_entry if isinstance(exclude_entry, list) else [exclude_entry]
            ids_to_exclude = list(dict.fromkeys(e for e in raw_ids if e is not None))
            if ids_to_exclude:
                must_not_conditions.append(
                    qdrant_models.FieldCondition(
                        key="ID",
                        match=qdrant_models.MatchAny(any=ids_to_exclude),
                    )
                )

        query_filter = qdrant_models.Filter(
            must=must_conditions_base if must_conditions_base else None,
            must_not=must_not_conditions if must_not_conditions else None,
        )

        requests.append(
            qdrant_models.QueryRequest(
                prefetch=[
                    qdrant_models.Prefetch(query=dense_vector, using="dense", limit=k * 2, filter=query_filter),
                    qdrant_models.Prefetch(query=sparse_query, using="sparse", limit=k * 2, filter=query_filter),
                ],
                query=qdrant_models.FusionQuery(fusion=qdrant_models.Fusion.RRF),
                limit=k,
                filter=query_filter,
                with_payload=True,
            )
        )

    try:
        batch_results = qdrant_client.query_batch_points(
            collection_name=INGREDIENT_COLLECTION_NAME,
            requests=requests,
        )
    except Exception as e:
        print(f"--- search_ingredient_hybrid_batch ERROR: {e} ---")
        return [[] for _ in queries]

    all_formatted = []
    for result in batch_results:
        formatted_results = []
        for point in result.points:
            payload = point.payload if point.payload else {}
            formatted_results.append({
                "name": payload.get("Name", "Unknown Ingredient"),
                "metadata": payload,
                "relevance_score": point.score
            })
        all_formatted.append(formatted_results)

    return all_formatted

def calculate_nutrition(payload: dict, grams: float) -> dict:
    multiplier = grams / 100.0
    ignore = {
        "ID",
        "Name",
        "mapped_id",
        "NaturalName",
        "dietary_tags",
        "unit_conversions",
        "page_content",
        "category",
        "RecipeId",
        "RecipeName",
    }
    result = {}
    for k, v in payload.items():
        if k in ignore:
            continue
        try:
            result[k] = round(float(v) * multiplier, 2)
        except (ValueError, TypeError):
            continue
    return result