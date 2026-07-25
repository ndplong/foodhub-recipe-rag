import json
import logging
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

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


class WelcomeRequest(BaseModel):
    task_id: str
    dietary_restrictions: list[str] = []
    primary_goal: Optional[str] = None
    ingredients: list[str] = []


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


class WelcomeResponse(BaseModel):
    task_id: str
    reply: str
    phase: str = "gather"
    known_info: dict = {}
    recipes: list[RecipeItem] = []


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
