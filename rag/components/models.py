from qdrant_client import QdrantClient
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from FlagEmbedding import BGEM3FlagModel
from .state import StartIntent, ActiveRecipeIntent, TurnDecision
import fasttext

from config import (
    EMBEDDING_DEVICE,
    ENABLE_THINKING,
    INGREDIENT_EMBEDDING_MODEL_NAME,
    OLLAMA_BASE_URL,
    QDRANT_URL,
    SMALL_LLM_BASE_URL,
    SMALL_LLM_MODEL_NAME,
    TRANSLATION_BACKEND,
    TRANSLATION_MODEL,
    TRANSLATION_NUM_GPU,
)
from scripts.bootstrap_models import ensure_lid_model

_models_ready = False

# Qwen3: same as Linux vLLM --default-chat-template-kwargs '{"enable_thinking": false}'
_CHAT_TEMPLATE_KWARGS = {"enable_thinking": ENABLE_THINKING}
_OPENAI_EXTRA_BODY = {
    "chat_template_kwargs": _CHAT_TEMPLATE_KWARGS,
    # Some OpenAI-compatible servers (incl. Qwen3) also read this top-level flag
    "enable_thinking": ENABLE_THINKING,
}


def _chat_openai(**kwargs) -> ChatOpenAI:
    """ChatOpenAI with Qwen3 thinking disabled by default (matches AWQ compose)."""
    return ChatOpenAI(
        base_url=SMALL_LLM_BASE_URL,
        api_key="none",
        model=SMALL_LLM_MODEL_NAME,
        extra_body=_OPENAI_EXTRA_BODY,
        **kwargs,
    )


embedding_model = BGEM3FlagModel(
    INGREDIENT_EMBEDDING_MODEL_NAME,
    use_fp16=EMBEDDING_DEVICE == "cuda",
    device=EMBEDDING_DEVICE,
)

qdrant_client = QdrantClient(url=QDRANT_URL)

small_llm = _chat_openai(
    temperature=0.3,
    presence_penalty=0.2,
    frequency_penalty=0.2,
    stop=["<|im_end|>", "<|endoftext|>"],
    seed=42,
)

intent_llm_base = _chat_openai(
    temperature=0.1,
    max_tokens=1024,
    presence_penalty=0.2,
    frequency_penalty=0.2,
    stop=["<|im_end|>", "<|endoftext|>"],
    seed=42,
)

start_intent_llm = intent_llm_base.with_structured_output(
    StartIntent,
    method="json_schema",
    strict=True
)

active_intent_llm = intent_llm_base.with_structured_output(
    ActiveRecipeIntent,
    method="json_schema",
    strict=True
)

turn_decision_llm = intent_llm_base.with_structured_output(
    TurnDecision,
    method="json_schema",
    strict=True,
)

if TRANSLATION_BACKEND == "openai":
    # Mac / Docker Model Runner: reuse OpenAI-compatible LLM (no host Ollama)
    _translation_model = TRANSLATION_MODEL
    if not _translation_model or _translation_model == "demonbyron/HY-MT1.5-1.8B":
        _translation_model = SMALL_LLM_MODEL_NAME
    translation_llm = ChatOpenAI(
        base_url=SMALL_LLM_BASE_URL,
        api_key="none",
        model=_translation_model,
        temperature=0.7,
        max_tokens=1024,
        seed=42,
        extra_body=_OPENAI_EXTRA_BODY,
    )
else:
    translation_llm = ChatOllama(
        base_url=OLLAMA_BASE_URL,
        model=TRANSLATION_MODEL or "demonbyron/HY-MT1.5-1.8B",
        top_k=20,
        top_p=0.6,
        repeat_penalty=1.05,
        temperature=0.7,
        num_gpu=TRANSLATION_NUM_GPU,
    )

lang_model = fasttext.load_model(str(ensure_lid_model()))


def strip_thinking(text: str) -> str:
    """Remove Qwen3 <think>...</think> blocks if the server ignored enable_thinking=false."""
    if not text or "<think>" not in text:
        return text
    import re

    cleaned = re.sub(r"<think>[\s\S]*?</think>\s*", "", text, flags=re.IGNORECASE)
    return cleaned.strip() or text.strip()


def initialize_models() -> None:
    """Mark runtime models ready after process import/bootstrap."""
    global _models_ready
    ensure_lid_model()
    _ = (
        embedding_model,
        lang_model,
        small_llm,
        start_intent_llm,
        active_intent_llm,
        turn_decision_llm,
        translation_llm,
        qdrant_client,
    )
    _models_ready = True


def models_ready() -> bool:
    return _models_ready
