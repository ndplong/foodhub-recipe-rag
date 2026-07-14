"""Fast AsyncOpenAI reviewer for Modal (bypasses LangChain overhead)."""

from __future__ import annotations

from openai import AsyncOpenAI

from data_preprocess.prompt_text import (
    RETRY_SYSTEM_SUFFIX,
    SYSTEM_PROMPT,
    USER_PROMPT,
)
from data_preprocess.review_core import error_review, recipe_to_llm_input
from data_preprocess.schemas import RecipeQualityReview

REVIEW_JSON_SCHEMA = RecipeQualityReview.model_json_schema()


def make_async_openai_reviewer(
    base_url: str,
    model: str,
    *,
    temperature: float = 0.1,
    max_tokens: int = 256,
    max_connections: int = 128,
):
    import httpx

    http_client = httpx.AsyncClient(
        limits=httpx.Limits(
            max_connections=max_connections + 20,
            max_keepalive_connections=max_connections,
        ),
        timeout=httpx.Timeout(180.0, connect=30.0),
    )
    client = AsyncOpenAI(
        base_url=base_url,
        api_key="none",
        max_retries=1,
        http_client=http_client,
    )

    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "recipe_quality_review",
            "schema": REVIEW_JSON_SCHEMA,
            "strict": True,
        },
    }

    async def _call(
        user_content: str,
        *,
        system: str,
        tokens: int,
    ) -> RecipeQualityReview:
        response = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ],
            temperature=temperature,
            max_tokens=tokens,
            response_format=response_format,
        )
        content = response.choices[0].message.content
        if not content:
            raise ValueError("Empty LLM response")
        return RecipeQualityReview.model_validate_json(content)

    async def review_row(row, truncate_chars: int) -> RecipeQualityReview:
        llm_input = recipe_to_llm_input(row, truncate_chars)
        user_content = USER_PROMPT.format(**llm_input)
        try:
            return await _call(
                user_content, system=SYSTEM_PROMPT, tokens=max_tokens
            )
        except Exception as first_exc:
            # Truncation / EOF / invalid JSON often from long prompts — retry compact.
            try:
                retry_truncate = max(200, truncate_chars // 2)
                retry_input = recipe_to_llm_input(row, retry_truncate)
                retry_user = USER_PROMPT.format(**retry_input)
                return await _call(
                    retry_user,
                    system=SYSTEM_PROMPT + RETRY_SYSTEM_SUFFIX,
                    tokens=min(max_tokens, 192),
                )
            except Exception:
                return error_review(first_exc)

    return review_row, http_client
