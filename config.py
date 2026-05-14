import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
DATA_ROOT = REPO_ROOT / "data"
INGREDIENT_DIR = DATA_ROOT / "ingredient"
RECIPE_DIR = DATA_ROOT / "recipe"
CACHE_DIR = DATA_ROOT / "cache"
LOG_DIR = DATA_ROOT / "log"
OUTPUT_DIR = DATA_ROOT / "output"

CATEGORIES_JSON = OUTPUT_DIR / "categories.json"
INGREDIENTS_CSV = OUTPUT_DIR / "processed_ingredients.csv"

INPUT_RECIPES_CSV = RECIPE_DIR / "subset_30k_semantic_unique.csv"
PORTION_DATA_CSV = INGREDIENT_DIR / "food_portion.csv"
RECIPES_CSV = OUTPUT_DIR / "final_recipes.csv"

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
LLM_MODEL_NAME = "Qwen/Qwen3-4B-AWQ"
RERANKER_MODEL_NAME = "BAAI/bge-reranker-base"
SMALL_LLM_BASE_URL = "http://localhost:8000/v1"
SMALL_LLM_MODEL_NAME = "Qwen/Qwen3-4B-AWQ"
INGREDIENT_EMBEDDING_MODEL_NAME = "BAAI/bge-m3"

INGREDIENT_COLLECTION_NAME = "ingredients"
RECIPE_COLLECTION_NAME = "recipes"

ID_MAP_FILE = CACHE_DIR / "ner_to_id_cache.json"
REGISTRY_FILE = CACHE_DIR / "unit_cache.json"
PORTION_CACHE_FILE = CACHE_DIR / "portion_cache.json"
LOG_FILES = {
    "suspicious": LOG_DIR / "suspicious_recipes.jsonl",
    "dropped_recipe": LOG_DIR / "dropped_recipes.jsonl",
    "dropped_ing": LOG_DIR / "dropped_ingredients.jsonl",
}

MAX_CONCURRENT = 19

def ensure_directories() -> None:
    for path in [
        CACHE_DIR,
        LOG_DIR,
        OUTPUT_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)


ensure_directories()
