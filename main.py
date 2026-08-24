import json
import logging
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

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
from rag.meal_suggest import suggest_day
from rag.recipe_sync import delete_recipe_document, upsert_recipe_document
from rag.shopping_list import assign_aisles, group_shopping_list
from rag_service import run_chat, run_welcome

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    initialize_models()
    yield


app = FastAPI(title="FoodHub Text RAG", lifespan=lifespan)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    task_id: str
    message: str
    conversation_history: list[ChatMessage] = []
    dietary_restrictions: list[str] = []
    primary_goal: Optional[str] = None
    ingredients: list[str] = []
    selected_option_index: Optional[int] = None
    user_id: Optional[int] = None
    language: Optional[str] = None  # ISO 639-1, e.g. "vi" | "en"


class WelcomeRequest(BaseModel):
    task_id: str
    dietary_restrictions: list[str] = []
    primary_goal: Optional[str] = None
    ingredients: list[str] = []
    user_id: Optional[int] = None
    language: Optional[str] = None  # ISO 639-1, e.g. "vi" | "en"


class RecipeItem(BaseModel):
    recipe_id: Optional[str] = None
    title: str
    ingredients: list[str] = []
    directions: list[str] = []
    ner: list[str] = []
    estimated_servings: Optional[int] = None
    mapped_ingredients: list[dict] = []
    dietary_restrictions: list[str] = []


class ChatResponse(BaseModel):
    task_id: str
    reply: str
    phase: str = "gather"
    recipes: list[RecipeItem] = []
    options: Optional[list[dict]] = None


class WelcomeResponse(BaseModel):
    task_id: str
    reply: str
    phase: str = "gather"
    known_info: dict = {}
    recipes: list[RecipeItem] = []


class MappedIngredientPayload(BaseModel):
    mapped_id: int
    mapped_name: str = ""
    total_grams: float = 0.0
    grams_per_serving: float = 0.0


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


class RecipeUpsertResponse(BaseModel):
    ok: bool = True
    recipe_id: int


class MealDaySuggestRequest(BaseModel):
    dietary_restrictions: list[str] = []
    primary_goal: Optional[str] = None
    calorie_target: Optional[int] = None
    protein_target: Optional[int] = None
    language: Optional[str] = None
    exclude_recipe_ids: list[int] = []
    exclude_recipe_names: list[str] = []
    k: int = Field(default=5, ge=1, le=10)
    user_id: Optional[int] = None


class MealDaySuggestResponse(BaseModel):
    breakfast: list[RecipeItem] = []
    lunch: list[RecipeItem] = []
    dinner: list[RecipeItem] = []


class ShoppingListRecipeInput(BaseModel):
    recipe_id: int
    title: str
    planned_servings: float = 1
    estimated_servings: Optional[int] = None
    ingredients: list[str] = []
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


class AssignAislesRequest(BaseModel):
    ingredients: list[str] = []


class AssignAislesResponse(BaseModel):
    aisle_keys: list[str] = []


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
        result = run_welcome(payload)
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
        result = run_chat(payload)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG inference failed: {exc}") from exc

    return ChatResponse(**result)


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
        result = suggest_day(payload)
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
        result = group_shopping_list(payload)
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Shopping-list grouping failed: {exc}"
        ) from exc
    return ShoppingListGroupResponse(**result)


@app.post("/v1/recipes/assign-aisles", response_model=AssignAislesResponse)
def recipes_assign_aisles(body: AssignAislesRequest):
    if not models_ready():
        raise HTTPException(status_code=503, detail="Models are not ready")

    prefer_primary_llm()
    payload = body.model_dump()
    logger.info(
        "--- ASSIGN AISLES PAYLOAD ---\n%s",
        json.dumps(payload, ensure_ascii=False, indent=2),
    )
    try:
        result = assign_aisles(payload)
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Assigning aisle keys failed: {exc}"
        ) from exc
    return AssignAislesResponse(**result)


@app.post("/v1/recipes/upsert", response_model=RecipeUpsertResponse)
def upsert_recipe(body: RecipeUpsertRequest):
    if not models_ready():
        raise HTTPException(status_code=503, detail="Models are not ready")
    try:
        result = upsert_recipe_document(body.model_dump())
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
