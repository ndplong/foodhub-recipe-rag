"""LLM clients with primary host → fallback runtime failover."""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Optional

import httpx
from langchain_core.runnables import Runnable
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from qdrant_client import QdrantClient

from config import (
    ENABLE_THINKING,
    QDRANT_URL,
    SMALL_LLM_BASE_URL,
    INTENT_LLM_MAX_TOKENS,
    SMALL_LLM_MAX_TOKENS,
    SMALL_LLM_MODEL_NAME,
    normalize_openai_base_url,
)
from scripts.bootstrap_models import ensure_lid_model, ensure_spacy_model

from .embeddings import embedding_model
from .state import TurnDecision
from .usage import provider_name, record as record_usage

import fasttext
import spacy
import asyncio
import json
import re
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

_models_ready = False
_failover_lock = threading.Lock()

# Qwen3: same as Linux vLLM --default-chat-template-kwargs '{"enable_thinking": false}'
_CHAT_TEMPLATE_KWARGS = {"enable_thinking": ENABLE_THINKING}
_OPENAI_EXTRA_BODY = {
    "chat_template_kwargs": _CHAT_TEMPLATE_KWARGS,
    "enable_thinking": ENABLE_THINKING,
    "guided_decoding_backend": "xgrammar",
}


def _env(key: str, default: str = "") -> str:
    return (os.getenv(key) or default).strip()

def _is_vllm() -> bool:
    return _env("LLM_BACKEND", "vllm") == "vllm"


def _api_key() -> str:
    return _env("OLLAMA_API_KEY") or "none"

def _primary_url() -> str:
    return normalize_openai_base_url(_env("LLM_PRIMARY_BASE_URL"))


def _primary_model() -> str:
    return _env("LLM_PRIMARY_MODEL", "Qwen/Qwen3-4B-AWQ")


def _fallback_url() -> str:
    return normalize_openai_base_url(
        _env(
            "LLM_FALLBACK_BASE_URL",
            "http://model-runner.docker.internal:12434/engines/vllm/v1",
        )
    )


def _fallback_model() -> str:
    return _env(
        "LLM_FALLBACK_MODEL",
        "huggingface.co/qwen/qwen3-4b-mlx-4bit:latest",
    )


def _initial_source() -> str:
    src = _env("LLM_SOURCE")
    if src in {"primary", "fallback"}:
        return src
    # Infer from resolved SMALL_LLM_BASE_URL
    current = normalize_openai_base_url(SMALL_LLM_BASE_URL)
    if _primary_url() and current == _primary_url():
        return "primary"
    return "fallback"


_active_source = _initial_source()
_proxies: list["FailoverChatModel"] = []
_probe_cache_ok: Optional[bool] = None
_probe_cache_until = 0.0


def llm_status() -> dict[str, str]:
    if _active_source == "primary":
        url, model = _primary_url() or SMALL_LLM_BASE_URL, _primary_model() or SMALL_LLM_MODEL_NAME
    else:
        url, model = _fallback_url(), _fallback_model()
    if _active_source == "primary" and not _primary_url():
        url, model = SMALL_LLM_BASE_URL, SMALL_LLM_MODEL_NAME
    return {
        "llm_source": _active_source,
        "base_url": url or SMALL_LLM_BASE_URL,
        "model": model or SMALL_LLM_MODEL_NAME,
    }


def _probe_primary(timeout: float) -> bool:
    """Cheap GET /models on primary host. Fast fail on refused; bounded wait on hang."""
    url = _primary_url()
    if not url:
        return False
    models_url = f"{url.rstrip('/')}/models"
    try:
        # response = httpx.get(models_url, timeout=timeout)
        response = httpx.get(
            models_url,
            headers={"Authorization": f"Bearer {_api_key()}"},
            timeout=timeout,
        )
        return response.status_code < 400
    except Exception:
        return False


def _bind_all(source: str) -> None:
    global _active_source
    _active_source = source
    url, model = _endpoint_for(source)
    os.environ["SMALL_LLM_BASE_URL"] = url
    os.environ["SMALL_LLM_MODEL_NAME"] = model
    os.environ["LLM_SOURCE"] = source
    for proxy in _proxies:
        proxy._rebind(source)


def prefer_primary_llm(*, force: bool = False) -> dict[str, str]:
    """Prefer primary host when healthy; otherwise fallback.

    Call once per API request (chat/welcome). Short probe + small TTL cache so a
    single turn with many LLM calls does not probe repeatedly.
    """
    global _probe_cache_ok, _probe_cache_until

    if not _primary_url():
        return llm_status()

    timeout = float(_env("LLM_PRIMARY_HEALTH_TIMEOUT", "0.4"))
    ttl = float(_env("LLM_PRIMARY_HEALTH_CACHE_SECONDS", "2"))
    now = time.monotonic()

    with _failover_lock:
        use_cache = (
            not force
            and _probe_cache_ok is not None
            and now < _probe_cache_until
        )
        cached_ok = _probe_cache_ok if use_cache else None

    if cached_ok is None:
        primary_ok = _probe_primary(timeout)
        with _failover_lock:
            _probe_cache_ok = primary_ok
            _probe_cache_until = time.monotonic() + ttl
    else:
        primary_ok = cached_ok

    if primary_ok:
        _switch_all_to_primary()
    elif _active_source == "primary":
        _switch_all_to_fallback(RuntimeError("primary host /models health check failed"))

    return llm_status()


def _is_transport_error(exc: BaseException) -> bool:
    if isinstance(
        exc,
        (
            httpx.TransportError,
            httpx.TimeoutException,
            httpx.HTTPStatusError,
            ConnectionError,
            TimeoutError,
            OSError,
        ),
    ):
        return True
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    needles = (
        "connection",
        "timeout",
        "connect",
        "refused",
        "reset",
        "unreachable",
        "nodename",
        "name or service not known",
        "temporarily unavailable",
        "503",
        "502",
        "504",
        "api connection",
    )
    if any(n in name for n in ("connect", "timeout", "transport")):
        return True
    return any(n in msg for n in needles)


# def _make_chat_openai(base_url: str, model: str, **kwargs: Any) -> ChatOpenAI:
#     extra_body = kwargs.pop("extra_body", _OPENAI_EXTRA_BODY)
#     return ChatOpenAI(
#         base_url=base_url,
#         api_key="none",
#         model=model,
#         extra_body=extra_body,
#         **kwargs,
#     )

def _make_chat_openai(base_url: str, model: str, **kwargs: Any) -> ChatOpenAI:
    requested_body = kwargs.pop("extra_body", _OPENAI_EXTRA_BODY)
    # chat_template_kwargs / guided_decoding_backend are vLLM-only
    extra_body = (
        requested_body
        if _is_vllm()
        else {"reasoning_effort": _env("LLM_REASONING_EFFORT", "low")}
    )
    return ChatOpenAI(
        base_url=base_url,
        api_key=_api_key(),
        model=model,
        extra_body=extra_body,
        **kwargs,
    )

def _endpoint_for(source: str) -> tuple[str, str]:
    if source == "primary":
        url = _primary_url() or normalize_openai_base_url(
            _env("SMALL_LLM_BASE_URL", SMALL_LLM_BASE_URL)
        )
        model = _primary_model() or _env("SMALL_LLM_MODEL_NAME", SMALL_LLM_MODEL_NAME)
        return url, model
    return _fallback_url(), _fallback_model()


def _switch_all_to_fallback(reason: BaseException) -> bool:
    """Switch every FailoverChatModel to fallback runtime. Returns True if switched."""
    global _probe_cache_ok, _probe_cache_until
    with _failover_lock:
        if _active_source == "fallback":
            return False
        if not _fallback_url():
            return False
        logger.warning(
            "Primary LLM failed (%s); switching all clients to fallback %s",
            reason,
            _fallback_url(),
        )
        print(
            f"---> Primary LLM failed ({reason}); switching to fallback "
            f"{_fallback_url()} ({_fallback_model()})",
            flush=True,
        )
        _probe_cache_ok = False
        _probe_cache_until = time.monotonic() + float(
            _env("LLM_PRIMARY_HEALTH_CACHE_SECONDS", "2")
        )
        _bind_all("fallback")
        return True


def _switch_all_to_primary() -> bool:
    """Switch back to primary host when it is healthy again."""
    global _probe_cache_ok, _probe_cache_until
    with _failover_lock:
        if not _primary_url():
            return False
        if _active_source == "primary":
            return False
        logger.info("Primary LLM healthy again; switching back to primary host")
        print(
            f"---> Primary LLM healthy; switching back to primary host "
            f"{_primary_url()} ({_primary_model()})",
            flush=True,
        )
        _probe_cache_ok = True
        _probe_cache_until = time.monotonic() + float(
            _env("LLM_PRIMARY_HEALTH_CACHE_SECONDS", "2")
        )
        _bind_all("primary")
        return True


def _track(message: Any) -> None:
    record_usage(
        message,
        provider=provider_name(_active_source),
        model=_endpoint_for(_active_source)[1],
    )

def _structured_mode() -> str:
    """'native' = with_structured_output (vLLM guided decoding).
    'prompt_json' = schema in the prompt, parse + validate ourselves.
    STRUCTURED_MODE overrides; otherwise vLLM -> native, anything else -> prompt_json."""
    mode = _env("STRUCTURED_MODE").lower()
    if mode in {"native", "prompt_json"}:
        return mode
    return "native" if _is_vllm() else "prompt_json"

class FailoverStructured(Runnable):
    """Structured-output wrapper that retries once after primary→fallback failover."""

    def __init__(self, parent: "FailoverChatModel", schema: Any, **kwargs: Any):
        super().__init__()
        self._parent = parent
        self._schema = schema
        self._kwargs = kwargs

    def _bound(self):
        kwargs = {**self._kwargs, "include_raw": True}
        return self._parent._llm.with_structured_output(self._schema, **kwargs)

    def _error(self, exc: BaseException) -> RuntimeError:
        schema_name = getattr(self._schema, "__name__", str(self._schema))
        return RuntimeError(f"Structured output failed for {schema_name}: {exc}")

    def _parsed(self, result: Any) -> Any:
        if isinstance(result, dict) and "parsed" in result:
            _track(result.get("raw"))
            parsed = result.get("parsed")
            if parsed is None:
                raise self._error(result.get("parsing_error") or "structured parse failed")
            return parsed
        _track(result)
        return result

    @staticmethod
    def _to_messages(input: Any) -> list:
        if hasattr(input, "to_messages"):  # PromptValue from `prompt | structured`
            return list(input.to_messages())
        if isinstance(input, str):
            return [HumanMessage(content=input)]
        return list(input)

    def _prompt_json_invoke(self, input: Any, config: Optional[Any] = None, retries: int = 2) -> Any:
        schema_json = json.dumps(self._schema.model_json_schema(), ensure_ascii=False)
        messages = self._to_messages(input) + [
            HumanMessage(
                content=(
                    "Respond with ONLY a single JSON object that matches this JSON schema. "
                    "No prose, no markdown, no code fences.\n" + schema_json
                )
            )
        ]
        last: Optional[BaseException] = None
        for _ in range(retries + 1):
            try:
                # FailoverChatModel.invoke handles primary->fallback failover and usage tracking
                reply = self._parent.invoke(messages, config=config)
            except Exception as exc:
                raise self._error(exc) from exc  # transport errors: don't retry here
            text = strip_thinking(reply.content or "")
            match = re.search(r"\{.*\}", text, re.DOTALL)
            try:
                if not match:
                    raise ValueError(f"no JSON object in reply: {text[:80]!r}")
                return self._schema.model_validate_json(match.group(0))
            except Exception as exc:
                last = exc  # parse/validation failure: retry
        raise self._error(last) from last

    def invoke(self, input: Any, config: Optional[Any] = None, **kwargs: Any) -> Any:
        if _structured_mode() == "prompt_json":
            return self._prompt_json_invoke(input, config)
        try:
            result = self._bound().invoke(input, config=config, **kwargs)
        except Exception as exc:
            if _active_source == "primary" and _is_transport_error(exc):
                if _switch_all_to_fallback(exc):
                    try:
                        result = self._bound().invoke(input, config=config, **kwargs)
                    except Exception as fallback_exc:
                        raise self._error(fallback_exc) from fallback_exc
                else:
                    raise self._error(exc) from exc
            else:
                raise self._error(exc) from exc
        return self._parsed(result)

    async def ainvoke(
        self, input: Any, config: Optional[Any] = None, **kwargs: Any
    ) -> Any:
        if _structured_mode() == "prompt_json":
            return await asyncio.to_thread(self._prompt_json_invoke, input, config)
        try:
            result = await self._bound().ainvoke(input, config=config, **kwargs)
        except Exception as exc:
            if _active_source == "primary" and _is_transport_error(exc):
                if _switch_all_to_fallback(exc):
                    try:
                        result = await self._bound().ainvoke(
                            input, config=config, **kwargs
                        )
                    except Exception as fallback_exc:
                        raise self._error(fallback_exc) from fallback_exc
                else:
                    raise self._error(exc) from exc
            else:
                raise self._error(exc) from exc
        return self._parsed(result)

    def batch(self, inputs: Any, config: Optional[Any] = None, **kwargs: Any) -> Any:
        if _structured_mode() == "prompt_json":
            inputs = list(inputs)
            # RunnableSequence.batch passes one config per input (a list);
            # a direct .batch() call may pass a single dict or None.
            configs = list(config) if isinstance(config, list) else [config] * len(inputs)
            with ThreadPoolExecutor(max_workers=4) as pool:
                return list(pool.map(
                    lambda pair: self._prompt_json_invoke(pair[0], pair[1]),
                    zip(inputs, configs),
                ))
        try:
            results = self._bound().batch(inputs, config=config, **kwargs)
        except Exception as exc:
            if _active_source == "primary" and _is_transport_error(exc):
                if _switch_all_to_fallback(exc):
                    try:
                        results = self._bound().batch(inputs, config=config, **kwargs)
                    except Exception as fallback_exc:
                        raise self._error(fallback_exc) from fallback_exc
                else:
                    raise self._error(exc) from exc
            else:
                raise self._error(exc) from exc
        return [self._parsed(item) for item in results]


class FailoverChatModel(Runnable):
    """Stable Runnable identity; swaps inner ChatOpenAI on primary failure."""

    def __init__(self, **chat_kwargs: Any):
        super().__init__()
        self._chat_kwargs = chat_kwargs
        self._source = _active_source
        self._llm = self._build(self._source)
        _proxies.append(self)

    def _build(self, source: str) -> ChatOpenAI:
        url, model = _endpoint_for(source)
        return _make_chat_openai(url, model, **self._chat_kwargs)

    def _rebind(self, source: str) -> None:
        self._source = source
        self._llm = self._build(source)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> FailoverStructured:
        return FailoverStructured(self, schema, **kwargs)

    def invoke(self, input: Any, config: Optional[Any] = None, **kwargs: Any) -> Any:
        try:
            result = self._llm.invoke(input, config=config, **kwargs)
        except Exception as exc:
            if _active_source == "primary" and _is_transport_error(exc):
                if _switch_all_to_fallback(exc):
                    result = self._llm.invoke(input, config=config, **kwargs)
                else:
                    raise
            else:
                raise
        _track(result)
        return result

    async def ainvoke(
        self, input: Any, config: Optional[Any] = None, **kwargs: Any
    ) -> Any:
        try:
            result = await self._llm.ainvoke(input, config=config, **kwargs)
        except Exception as exc:
            if _active_source == "primary" and _is_transport_error(exc):
                if _switch_all_to_fallback(exc):
                    result = await self._llm.ainvoke(input, config=config, **kwargs)
                else:
                    raise
            else:
                raise
        _track(result)
        return result

    def batch(self, inputs: Any, config: Optional[Any] = None, **kwargs: Any) -> Any:
        try:
            results = self._llm.batch(inputs, config=config, **kwargs)
        except Exception as exc:
            if _active_source == "primary" and _is_transport_error(exc):
                if _switch_all_to_fallback(exc):
                    results = self._llm.batch(inputs, config=config, **kwargs)
                else:
                    raise
            else:
                raise
        _track(results)
        return results

    async def abatch(
        self, inputs: Any, config: Optional[Any] = None, **kwargs: Any
    ) -> Any:
        try:
            results = await self._llm.abatch(inputs, config=config, **kwargs)
        except Exception as exc:
            if _active_source == "primary" and _is_transport_error(exc):
                if _switch_all_to_fallback(exc):
                    results = await self._llm.abatch(inputs, config=config, **kwargs)
                else:
                    raise
            else:
                raise
        _track(results)
        return results

    def __getattr__(self, name: str) -> Any:
        # Forward bind / stream / etc. to inner client when needed
        return getattr(self._llm, name)


def _chat_openai(**kwargs: Any) -> FailoverChatModel:
    return FailoverChatModel(**kwargs)


qdrant_client = QdrantClient(url=QDRANT_URL)

small_llm = _chat_openai(
    temperature=0.3,
    max_tokens=SMALL_LLM_MAX_TOKENS,
    presence_penalty=0.2,
    frequency_penalty=0.2,
    stop=["<|im_end|>", "<|endoftext|>"],
    seed=42,
)

# Ingredient mapping: short structured JSON only (no Qwen3 thinking — 4k ctx).
mapping_llm = _chat_openai(
    temperature=0.2,
    max_tokens=1024,
    presence_penalty=0.1,
    frequency_penalty=0.1,
    stop=["<|im_end|>", "<|endoftext|>"],
    seed=42,
    extra_body={
        "chat_template_kwargs": {"enable_thinking": False},
        "enable_thinking": False,
        "guided_decoding_backend": "xgrammar",
    },
)

intent_llm_base = _chat_openai(
    temperature=0.1,
    max_tokens=INTENT_LLM_MAX_TOKENS,
    presence_penalty=0.2,
    frequency_penalty=0.2,
    stop=["<|im_end|>", "<|endoftext|>"],
    seed=42,
)

turn_decision_llm = intent_llm_base.with_structured_output(
    TurnDecision,
    method="json_schema",
    strict=True,
)

nlp = spacy.load(ensure_spacy_model())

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
    ensure_spacy_model()
    _ = (
        embedding_model,
        lang_model,
        nlp,
        small_llm,
        mapping_llm,
        turn_decision_llm,
        qdrant_client,
    )
    _models_ready = True
    status = llm_status()
    logger.info(
        "LLM ready source=%s url=%s model=%s",
        status["llm_source"],
        status["base_url"],
        status["model"],
    )
    print(
        f"---> LLM runtime source={status['llm_source']} "
        f"url={status['base_url']} model={status['model']}",
        flush=True,
    )


def models_ready() -> bool:
    return _models_ready
