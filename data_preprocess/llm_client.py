import asyncio
import time

import httpx
from langchain_openai import ChatOpenAI

from data_preprocess.config import (
    LLM_CONCURRENCY,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
    SERVICE_WAIT_SECONDS,
    SMALL_LLM_BASE_URL,
    SMALL_LLM_MODEL_NAME,
)
from data_preprocess.prompts import review_prompt
from data_preprocess.schemas import RecipeQualityReview


def wait_for_vllm() -> None:
    url = f"{SMALL_LLM_BASE_URL.rstrip('/')}/models"
    deadline = time.time() + SERVICE_WAIT_SECONDS
    while time.time() < deadline:
        try:
            response = httpx.get(url, timeout=5)
            if response.status_code < 500:
                print(f"vLLM is ready: {url}")
                return
        except httpx.HTTPError:
            pass
        print(f"Waiting for vLLM at {url} ...")
        time.sleep(5)
    raise TimeoutError(f"Timed out waiting for vLLM at {url}")


def build_review_chain():
    llm_kwargs = {
        "base_url": SMALL_LLM_BASE_URL,
        "api_key": "none",
        "model": SMALL_LLM_MODEL_NAME,
        "presence_penalty": 0.2,
        "frequency_penalty": 0.2,
        "stop": ["<|im_end|>", "<|endoftext|>"],
    }
    llm = ChatOpenAI(
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_TOKENS,
        **llm_kwargs,
    )
    return review_prompt | llm.with_structured_output(
        RecipeQualityReview, strict=True
    )


async def review_recipe_async(chain, recipe_input: dict, semaphore: asyncio.Semaphore):
    async with semaphore:
        return await chain.ainvoke(recipe_input)
