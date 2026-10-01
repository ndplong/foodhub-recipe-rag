"""In-process LLM token totals for one TextRAG request."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator, Optional

_PROVIDER = {"primary": "desktop", "fallback": "mac"}

_current: ContextVar[Optional[dict[str, Any]]] = ContextVar("llm_usage", default=None)


def provider_name(source: str) -> str:
    return _PROVIDER.get(source, source)


@contextmanager
def collect_usage() -> Iterator[None]:
    token = _current.set(
        {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "provider": None, "model": None}
    )
    try:
        yield
    finally:
        _current.reset(token)


def record(message: Any, *, provider: str, model: str) -> None:
    bucket = _current.get()
    if bucket is None or message is None:
        return
    if isinstance(message, list):
        for item in message:
            record(item, provider=provider, model=model)
        return
    if isinstance(message, dict) and "raw" in message:
        message = message.get("raw")
    prompt, completion = _tokens(message)
    bucket["prompt_tokens"] += prompt
    bucket["completion_tokens"] += completion
    bucket["calls"] += 1
    bucket["provider"] = provider
    bucket["model"] = model


def snapshot() -> Optional[dict[str, Any]]:
    bucket = _current.get()
    if bucket is None:
        return None
    prompt = int(bucket["prompt_tokens"] or 0)
    completion = int(bucket["completion_tokens"] or 0)
    return {
        "provider": bucket["provider"],
        "model": bucket["model"],
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "calls": int(bucket["calls"] or 0),
        "total_tokens": prompt + completion,
    }


def _tokens(message: Any) -> tuple[int, int]:
    meta = getattr(message, "usage_metadata", None) or {}
    if meta:
        return int(meta.get("input_tokens") or 0), int(meta.get("output_tokens") or 0)
    resp = getattr(message, "response_metadata", None) or {}
    usage = resp.get("token_usage") or resp.get("usage") or {}
    return int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
