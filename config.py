import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent


def recipe_data_root() -> Path:
    """Sibling DATN/recipe_data; in Docker: /recipe_data mount."""
    mounted = Path("/recipe_data")
    if mounted.is_dir():
        return mounted
    return REPO_ROOT.parent / "recipe_data"


DATA_ROOT = Path(os.getenv("DATA_ROOT", str(recipe_data_root())))
RECIPES_CSV = Path(os.getenv("RECIPES_CSV", str(DATA_ROOT / "recipes.csv")))
INGREDIENTS_CSV = Path(
    os.getenv("INGREDIENTS_CSV", str(DATA_ROOT / "ingredients.csv"))
)


def _recipe_translations_csv() -> Path:
    """Prefer recipe_translations.csv; also accept the singular filename."""
    env = os.getenv("RECIPE_TRANSLATIONS_CSV")
    if env:
        return Path(env)
    for name in ("recipe_translations.csv", "recipe_translation.csv"):
        path = DATA_ROOT / name
        if path.is_file():
            return path
    return DATA_ROOT / "recipe_translations.csv"


RECIPE_TRANSLATIONS_CSV = _recipe_translations_csv()
ID_MAP_FILE = Path(os.getenv("ID_MAP_FILE", str(DATA_ROOT / "ner_to_id_cache.json")))
REGISTRY_FILE = Path(os.getenv("REGISTRY_FILE", str(DATA_ROOT / "unit_cache.json")))

QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "Qwen/Qwen3-4B-AWQ")
SMALL_LLM_BASE_URL = os.getenv("SMALL_LLM_BASE_URL", "http://vllm:8000/v1")
SMALL_LLM_MODEL_NAME = os.getenv("SMALL_LLM_MODEL_NAME", LLM_MODEL_NAME)
# SMALL_LLM_MAX_TOKENS = int(os.getenv("SMALL_LLM_MAX_TOKENS", "2048"))
# # Turn/intent classifiers must stay tiny — large caps let Qwen pad unused fields to the limit.
# INTENT_LLM_MAX_TOKENS = int(os.getenv("INTENT_LLM_MAX_TOKENS", "1028"))

SMALL_LLM_MAX_TOKENS = None
INTENT_LLM_MAX_TOKENS = None

INGREDIENT_EMBEDDING_MODEL_NAME = os.getenv(
    "INGREDIENT_EMBEDDING_MODEL_NAME", "BAAI/bge-m3"
)
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cuda")
# local = FlagEmbedding in-process; http = HTTP embedding server (host.docker.internal)
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "local").strip().lower()
EMBEDDING_BASE_URL = os.getenv(
    "EMBEDDING_BASE_URL", "http://host.docker.internal:8005"
).rstrip("/")
TRANSLATION_NUM_GPU = int(os.getenv("TRANSLATION_NUM_GPU", "99"))
# ollama = Linux host Ollama; openai = same OpenAI-compatible LLM (fallback runtime)
TRANSLATION_BACKEND = os.getenv("TRANSLATION_BACKEND", "ollama").strip().lower()
TRANSLATION_MODEL = os.getenv("TRANSLATION_MODEL", "demonbyron/HY-MT1.5-1.8B")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434")
# Match Linux vLLM: --default-chat-template-kwargs '{"enable_thinking": false}'
ENABLE_THINKING = os.getenv("ENABLE_THINKING", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
HF_HOME = os.getenv("HF_HOME", "/cache/huggingface")
LID_MODEL_URL = os.getenv(
    "LID_MODEL_URL",
    "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin",
)
LID_MODEL_PATH = Path(
    os.getenv("LID_MODEL_PATH", str(Path(HF_HOME) / "lid.176.bin"))
)

INGREDIENT_COLLECTION_NAME = os.getenv("INGREDIENT_COLLECTION_NAME", "ingredients")
RECIPE_COLLECTION_NAME = os.getenv("RECIPE_COLLECTION_NAME", "recipes")
RECIPE_TRANSLATION_COLLECTION_NAME = os.getenv(
    "RECIPE_TRANSLATION_COLLECTION_NAME", "recipe_translations"
)


def normalize_openai_base_url(url: str) -> str:
    """Ensure OpenAI client base_url ends with /v1 (fallback runtime: /engines/v1 or /engines/vllm/v1)."""
    u = (url or "").strip().rstrip("/")
    if not u:
        return u
    if u.endswith("/v1"):
        return u
    # Prefer vLLM engine on the fallback runtime when only a host root is injected
    if "model-runner.docker.internal" in u or ":12434" in u:
        if "/engines/" not in u:
            return f"{u}/engines/vllm/v1"
    return f"{u}/v1"


SMALL_LLM_BASE_URL = normalize_openai_base_url(SMALL_LLM_BASE_URL)

DATA_ROOT.mkdir(parents=True, exist_ok=True)
Path(HF_HOME).mkdir(parents=True, exist_ok=True)
