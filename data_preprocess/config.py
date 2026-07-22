import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def recipe_data_root() -> Path:
    mounted = Path("/recipe_data")
    if mounted.is_dir():
        return mounted
    return REPO_ROOT.parent / "recipe_data"


DATA_ROOT = Path(os.getenv("DATA_ROOT", str(recipe_data_root())))
RECIPES_CSV = Path(os.getenv("RECIPES_CSV", str(DATA_ROOT / "recipes.csv")))
SMALL_LLM_BASE_URL = os.getenv("SMALL_LLM_BASE_URL", "http://vllm:8000/v1")
SMALL_LLM_MODEL_NAME = os.getenv(
    "SMALL_LLM_MODEL_NAME", os.getenv("LLM_MODEL_NAME", "Qwen/Qwen3-4B-AWQ")
)

PREPROCESS_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PREPROCESS_ROOT / "output"
CHECKPOINT_DIR = PREPROCESS_ROOT / "checkpoints"

REVIEW_CSV = OUTPUT_DIR / "recipes_for_review.csv"
CHECKPOINT_FILE = CHECKPOINT_DIR / "filter_progress.jsonl"
FINAL_RECIPES_CSV = DATA_ROOT / "final_recipes.csv"
RECIPES_BACKUP_CSV = DATA_ROOT / "recipes.csv.bak"

LLM_CONCURRENCY = int(os.getenv("FILTER_LLM_CONCURRENCY", "2"))
LLM_TEMPERATURE = float(os.getenv("FILTER_LLM_TEMPERATURE", "0.1"))
LLM_MAX_TOKENS = int(os.getenv("FILTER_LLM_MAX_TOKENS", "256"))
FIELD_TRUNCATE_CHARS = int(os.getenv("FILTER_FIELD_TRUNCATE_CHARS", "400"))
SERVICE_WAIT_SECONDS = int(os.getenv("SERVICE_WAIT_SECONDS", "600"))

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
