import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from langchain_openai import ChatOpenAI
from FlagEmbedding import BGEM3FlagModel
from .state import UserIntent

load_dotenv()

from config import (
    INGREDIENT_EMBEDDING_MODEL_NAME,
    LLM_MODEL_NAME,
    QDRANT_URL,
    SMALL_LLM_BASE_URL,
)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

embedding_model = BGEM3FlagModel(INGREDIENT_EMBEDDING_MODEL_NAME, use_fp16=False)

qdrant_client = QdrantClient(url=QDRANT_URL)

small_llm = ChatOpenAI(
    base_url=SMALL_LLM_BASE_URL,
    api_key="none",
    model=LLM_MODEL_NAME,
    temperature=0.0
)

intent_llm = small_llm.with_structured_output(UserIntent)