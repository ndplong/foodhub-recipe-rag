import json
import logging
from contextlib import asynccontextmanager
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from config import (
    EMBEDDING_BACKEND,
    EMBEDDING_BASE_URL,
    QDRANT_URL,
    RECIPE_COLLECTION_NAME,
    SMALL_LLM_MAX_TOKENS,
)
from rag.components.models import (
    initialize_models,
    models_ready,
    prefer_primary_llm,
)
from rag.components.usage import collect_usage, snapshot
from rag.meal_suggest import suggest_day
from rag.recipe_sync import delete_recipe_document, upsert_recipe_document
from rag.shopping_list import group_shopping_list
from rag_service import run_chat, run_welcome, run_profile_refine

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    initialize_models()
    yield


app = FastAPI(title="FoodHub Text RAG", lifespan=lifespan)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str


class ChatRequest(BaseModel):
    session_id: str
    message: str = ""
    conversation_history: list[ChatMessage] = []
    graph_state: dict = Field(default_factory=dict)
    # Preferred nested profile (UserProfile keys). Validated/salvaged in rag_service.
    # Keep as dict so one bad field cannot 422 the whole chat turn.
    user_profile: Optional[dict[str, Any]] = None
    # Legacy flat keys — used only when user_profile is absent/incomplete.
    dietary_restrictions: list[str] = []
    primary_goal: Optional[str] = None
    ingredients: list[str] = []
    selected_option_index: Optional[int] = None
    user_id: Optional[int] = None
    language: Optional[str] = None  # ISO 639-1, e.g. "vi" | "en"
    behavioral_preferences: Optional[dict[str, Any]] = None


class WelcomeRequest(BaseModel):
    session_id: str
    user_profile: Optional[dict[str, Any]] = None
    dietary_restrictions: list[str] = []
    primary_goal: Optional[str] = None
    ingredients: list[str] = []
    user_id: Optional[int] = None
    language: Optional[str] = None  # ISO 639-1, e.g. "vi" | "en"


class ProfileRefineRequest(BaseModel):
    session_id: str
    user_profile: Optional[dict[str, Any]] = None
    conversation_history: list[ChatMessage] = []
    language: Optional[str] = None


class ProfileRefineResponse(BaseModel):
    user_profile: dict[str, Any] = Field(default_factory=dict)
    usage: Optional[dict] = None


class RecipeItem(BaseModel):
    recipe_id: Optional[str] = None
    title: str
    ingredients: list[str] = []
    directions: list[str] = []
    ner: list[str] = []
    estimated_servings: Optional[int] = None
    mapped_ingredients: list[dict] = []
    dietary_restrictions: list[str] = []
    recommendation_reason: Optional[str] = None


class RecipeReason(BaseModel):
    recipe_id: str
    reason: str


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    phase: str = "gather"
    options: Optional[list[dict]] = None
    recipe_reasons: list[RecipeReason] = []
    summarized_messages: list[ChatMessage] = []
    graph_state: dict = Field(default_factory=dict)
    usage: Optional[dict] = None


class WelcomeResponse(BaseModel):
    session_id: str
    reply: str
    phase: str = "gather"
    known_info: dict = {}
    summarized_messages: list[ChatMessage] = []
    graph_state: dict = Field(default_factory=dict)
    usage: Optional[dict] = None


class MappedIngredientPayload(BaseModel):
    mapped_id: int
    mapped_name: str = ""
    total_grams: float = 0.0
    grams_per_serving: float = 0.0
    aisle: str = ""


class RecipeUpsertRequest(BaseModel):
    recipe_id: int
    title: str = Field(min_length=1)
    ingredients: list[str] = []
    directions: list[str] = []
    ner: list[str] = []
    estimated_servings: Optional[int] = None
    mapped_ingredients: list[MappedIngredientPayload] = []
    dietary_restrictions: list[str] = []
    owner_id: Optional[int] = None
    visibility: Literal["private", "public"] = "private"
    remap: bool = False
    require_all: bool = Field(
        default=True,
        description=(
            "If true, every ingredient line must map to the catalog "
            "(400 on any failure). If false, keep successfully mapped lines only."
        ),
    )


class RecipeUpsertResponse(BaseModel):
    ok: bool = True
    recipe_id: int
    ingredients: list[str] = []
    ner: list[str] = []
    estimated_servings: Optional[int] = None
    mapped_ingredients: list[MappedIngredientPayload] = []
    nutritions: Optional[dict] = None


class MealDaySuggestRequest(BaseModel):
    dietary_restrictions: list[str] = []
    primary_goal: Optional[str] = None
    # Keep existing meal-day names (differ from chat target_* keys).
    calorie_target: Optional[int] = None
    protein_target: Optional[int] = None
    excluded_ingredients: list[str] = []
    favorite_foods: list[str] = []
    disliked_ingredients: list[str] = []
    language: Optional[str] = None
    exclude_recipe_ids: list[int] = []
    exclude_recipe_names: list[str] = []
    k: int = Field(default=5, ge=1, le=10)
    user_id: Optional[int] = None
    behavioral_preferences: Optional[dict[str, Any]] = None


class MealDaySuggestResponse(BaseModel):
    breakfast: list[RecipeItem] = []
    lunch: list[RecipeItem] = []
    dinner: list[RecipeItem] = []
    usage: Optional[dict] = None


class ShoppingListRecipeInput(BaseModel):
    recipe_id: int
    title: str
    planned_servings: float = 1
    estimated_servings: Optional[int] = None
    ingredients: list[str] = []
    aisles: list[str] = []
    aisle_keys: list[str] = []


class ShoppingListGroupRequest(BaseModel):
    language: Optional[str] = None
    recipes: list[ShoppingListRecipeInput] = []


class ShoppingListSourceOut(BaseModel):
    recipe_id: int
    recipe_title: str = ""
    servings: float = 1
    line: str = ""


class ShoppingListItemOut(BaseModel):
    key: str
    name: str
    quantity_text: str = ""
    sources: list[ShoppingListSourceOut] = []


class ShoppingListGroupOut(BaseModel):
    aisle_key: str
    aisle: str = ""
    items: list[ShoppingListItemOut] = []


class ShoppingListGroupResponse(BaseModel):
    groups: list[ShoppingListGroupOut] = []
    usage: Optional[dict] = None


class IngredientLookupRequest(BaseModel):
    queries: list[str] = Field(min_length=1)
    k: int = Field(default=1, ge=1, le=8)


class IngredientLookupHit(BaseModel):
    query: str
    mapped_id: Optional[int] = None
    mapped_name: str = ""
    score: Optional[float] = None


class IngredientLookupResponse(BaseModel):
    results: list[IngredientLookupHit] = []


@app.get("/health")
def health():
    if not models_ready():
        raise HTTPException(status_code=503, detail="Models are still loading")
    # Refresh routing preference so /health reflects live primary host status
    status = prefer_primary_llm()
    payload = {
        "status": "ok",
        "qdrant_url": QDRANT_URL,
        "recipe_collection": RECIPE_COLLECTION_NAME,
        "llm_source": status["llm_source"],
        "llm_base_url": status["base_url"],
        "llm_model": status["model"],
        "llm_max_output_tokens": SMALL_LLM_MAX_TOKENS,
        "embedding_backend": EMBEDDING_BACKEND,
    }
    if EMBEDDING_BACKEND.lower() in {"http", "remote", "mac"}:
        payload["embedding_base_url"] = EMBEDDING_BASE_URL
        try:
            import httpx

            er = httpx.get(f"{EMBEDDING_BASE_URL.rstrip('/')}/health", timeout=2)
            payload["embedding_health"] = er.json() if er.status_code < 400 else {
                "status": "error",
                "http": er.status_code,
            }
        except Exception as exc:  # noqa: BLE001
            payload["embedding_health"] = {"status": "unreachable", "error": str(exc)}
    return payload


@app.post("/v1/session/welcome", response_model=WelcomeResponse)
def welcome(body: WelcomeRequest):
    if not models_ready():
        raise HTTPException(status_code=503, detail="Models are not ready")

    prefer_primary_llm()
    payload = body.model_dump()
    logger.info(
        "--- WELCOME PAYLOAD ---\n%s",
        json.dumps(payload, ensure_ascii=False, indent=2),
    )

    try:
        with collect_usage():
            result = run_welcome(payload)
            result["usage"] = snapshot()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Welcome failed: {exc}") from exc

    return WelcomeResponse(**result)


@app.post("/v1/chat", response_model=ChatResponse)
def chat(body: ChatRequest):
    if not models_ready():
        raise HTTPException(status_code=503, detail="Models are not ready")

    prefer_primary_llm()
    payload = body.model_dump()
    logger.info(
        "--- CLIENT PAYLOAD ---\n%s",
        json.dumps(payload, ensure_ascii=False, indent=2),
    )
    print("--- CLIENT PAYLOAD ---")
    print(json.dumps(payload, ensure_ascii=False, indent=2))

    try:
        with collect_usage():
            result = run_chat(payload)
            result["usage"] = snapshot()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG inference failed: {exc}") from exc

    return ChatResponse(**result)


@app.post("/v1/profile/refine", response_model=ProfileRefineResponse)
def profile_refine(body: ProfileRefineRequest):
    if not models_ready():
        raise HTTPException(status_code=503, detail="Models are not ready")

    prefer_primary_llm()
    payload = body.model_dump()
    logger.info(
        "--- PROFILE REFINE PAYLOAD ---\n%s",
        json.dumps(payload, ensure_ascii=False, indent=2),
    )
    try:
        with collect_usage():
            result = run_profile_refine(payload)
            result["usage"] = snapshot()
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Profile refine failed: {exc}"
        ) from exc
    return ProfileRefineResponse(**result)


@app.post("/v1/meals/suggest-day", response_model=MealDaySuggestResponse)
def meals_suggest_day(body: MealDaySuggestRequest):
    if not models_ready():
        raise HTTPException(status_code=503, detail="Models are not ready")

    prefer_primary_llm()
    payload = body.model_dump()
    logger.info(
        "--- MEAL SUGGEST-DAY PAYLOAD ---\n%s",
        json.dumps(payload, ensure_ascii=False, indent=2),
    )
    try:
        with collect_usage():
            result = suggest_day(payload)
            result["usage"] = snapshot()
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Meal suggest-day failed: {exc}"
        ) from exc
    return MealDaySuggestResponse(**result)


@app.post("/v1/meals/group-shopping-list", response_model=ShoppingListGroupResponse)
def meals_group_shopping_list(body: ShoppingListGroupRequest):
    if not models_ready():
        raise HTTPException(status_code=503, detail="Models are not ready")

    prefer_primary_llm()
    payload = body.model_dump()
    logger.info(
        "--- SHOPPING LIST GROUP PAYLOAD ---\n%s",
        json.dumps(payload, ensure_ascii=False, indent=2),
    )
    try:
        with collect_usage():
            result = group_shopping_list(payload)
            result["usage"] = snapshot()
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Shopping-list grouping failed: {exc}"
        ) from exc
    return ShoppingListGroupResponse(**result)


@app.post("/v1/recipes/upsert", response_model=RecipeUpsertResponse)
def upsert_recipe(body: RecipeUpsertRequest):
    """Map ingredient lines if needed, then upsert the recipe point in Qdrant."""
    if not models_ready():
        raise HTTPException(status_code=503, detail="Models are not ready")
    try:
        result = upsert_recipe_document(body.model_dump())
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Recipe upsert failed: {exc}") from exc
    return RecipeUpsertResponse(**result)


@app.delete("/v1/recipes/{recipe_id}", response_model=RecipeUpsertResponse)
def delete_recipe(recipe_id: int):
    if not models_ready():
        raise HTTPException(status_code=503, detail="Models are not ready")
    try:
        result = delete_recipe_document(recipe_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Recipe delete failed: {exc}") from exc
    return RecipeUpsertResponse(ok=True, recipe_id=recipe_id)


@app.post("/v1/ingredients/lookup", response_model=IngredientLookupResponse)
def lookup_ingredients(body: IngredientLookupRequest):
    """Map free-text ingredient names to USDA ids via Qdrant hybrid search."""
    if not models_ready():
        raise HTTPException(status_code=503, detail="Models are not ready")
    from rag.ingredient_lookup import lookup_ingredient_hits

    try:
        hits = lookup_ingredient_hits(body.queries, k=body.k)
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Ingredient lookup failed: {exc}"
        ) from exc
    return IngredientLookupResponse(results=[IngredientLookupHit(**hit) for hit in hits])
