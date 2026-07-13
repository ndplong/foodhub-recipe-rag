from qdrant_client import QdrantClient
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from FlagEmbedding import BGEM3FlagModel
from .state import StartIntent, ActiveRecipeIntent
import fasttext

from config import (
    INGREDIENT_EMBEDDING_MODEL_NAME,
    LLM_MODEL_NAME,
    QDRANT_URL,
    SMALL_LLM_BASE_URL,
)

embedding_model = BGEM3FlagModel(INGREDIENT_EMBEDDING_MODEL_NAME, use_fp16=False)

qdrant_client = QdrantClient(url=QDRANT_URL)

small_llm = ChatOpenAI(
    base_url=SMALL_LLM_BASE_URL,
    api_key="none",
    model=LLM_MODEL_NAME,
    temperature=0.3,
    presence_penalty=0.2,
    frequency_penalty=0.2,
    stop=["<|im_end|>", "<|endoftext|>"],
    seed=42,
)

intent_llm_base = ChatOpenAI(
    base_url=SMALL_LLM_BASE_URL,
    api_key="none",
    model=LLM_MODEL_NAME,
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

translation_llm = ChatOllama(
    model="demonbyron/HY-MT1.5-1.8B",
    top_k=20,
    top_p=0.6,
    repeat_penalty=1.05,
    temperature=0.7,
    num_gpu=0
)

lang_model = fasttext.load_model("lid.176.bin")