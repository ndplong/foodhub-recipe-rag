"""Stateless chat context: serialize history, rolling summary, overflow detect."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from rag.components.prompts import short_summarization_prompt

SUMMARY_PREFIX = "Summary of previous conversation:"
KEEP_LAST = 4
_SKIP_STATE = {
    "messages",
    "user_profile",
    "user_id",
    "user_language",
    "behavioral_preferences",
    "turn_action",
    "selected_name_or_index",
}


def snapshot_graph_state(state: dict[str, Any] | None) -> dict[str, Any]:
    src = state or {}
    return json.loads(
        json.dumps(
            {k: v for k, v in src.items() if k not in _SKIP_STATE and v is not None},
            default=str,
        )
    )


def apply_graph_state(payload_state: dict[str, Any] | None) -> dict[str, Any]:
    return dict(payload_state or {})


def messages_to_dicts(messages: list | None) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for msg in messages or []:
        if isinstance(msg, RemoveMessage):
            continue
        if isinstance(msg, dict):
            role, content = str(msg.get("role") or "assistant"), str(msg.get("content") or "")
        else:
            kind = getattr(msg, "type", "")
            role = {"human": "user", "ai": "assistant"}.get(kind, "system")
            content = str(getattr(msg, "content", "") or "")
        content = content.strip()
        if content:
            out.append({"role": role, "content": content})
    return out


def dicts_to_messages(history: list | None) -> list:
    messages = []
    for item in history or []:
        if isinstance(item, dict):
            role, content = str(item.get("role") or ""), str(item.get("content") or "")
        else:
            role = str(getattr(item, "role", "") or "")
            content = str(getattr(item, "content", "") or "")
        if not content:
            continue
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "system":
            messages.append(SystemMessage(content=content))
        else:
            messages.append(AIMessage(content=content))
    return messages


def is_context_overflow(exc: BaseException) -> bool:
    text = f"{exc} {type(exc).__name__} {exc.__cause__ or ''}".lower()
    return any(
        m in text
        for m in (
            "context_length",
            "maximum context",
            "too many tokens",
            "prompt is too long",
            "prompt too long",
            "context window",
        )
    )


def _conv(messages: list) -> list:
    return [m for m in messages if isinstance(m, (HumanMessage, AIMessage))]


def summarize_messages(messages: list | None, *, force: bool = False) -> list | None:
    """One system summary + last KEEP_LAST human/AI turns. None if nothing to do."""
    source = [m for m in (messages or []) if not isinstance(m, RemoveMessage)]
    conv = _conv(source)
    if not conv:
        return None
    if not force and len(conv) <= KEEP_LAST + 2:
        return None
    keep_n = min(2 if force else KEEP_LAST, len(conv))
    kept = conv[-keep_n:]
    older = conv[:-keep_n]
    prior = [
        m
        for m in source
        if isinstance(m, SystemMessage)
        and str(m.content or "").startswith(SUMMARY_PREFIX)
    ]
    to_compress = prior + older
    if not to_compress:
        return None

    lines = []
    for m in to_compress:
        role = "user" if isinstance(m, HumanMessage) else (
            "assistant" if isinstance(m, AIMessage) else "system"
        )
        lines.append(f"{role}: {m.content}")
    history_text = "\n".join(lines)[-24000:]

    from rag.components.models import small_llm

    summary = (short_summarization_prompt | small_llm).invoke(
        {"history_text": history_text}
    ).content.strip()
    new_list = []
    if summary:
        new_list.append(SystemMessage(content=f"{SUMMARY_PREFIX}\n{summary}"))
    new_list.extend(kept)
    return new_list


def reducer_replace(messages: list) -> list:
    return [RemoveMessage(id=REMOVE_ALL_MESSAGES), *messages]


def retry_on_context_overflow(node_fn):
    """Retry the same node once with summarized chat history on context overflow."""
    import functools

    @functools.wraps(node_fn)
    def wrapped(state):
        try:
            return node_fn(state)
        except Exception as exc:
            if not is_context_overflow(exc):
                raise
            summarized = summarize_messages(state.get("messages") or [], force=True)
            if not summarized:
                raise
            print(
                f"--- CONTEXT OVERFLOW in {node_fn.__name__}: "
                "summarizing history and retrying this node ---"
            )
            result = node_fn({**state, "messages": summarized}) or {}
            extra = result.get("messages")
            extras = extra if isinstance(extra, list) else ([extra] if extra is not None else [])
            return {**result, "messages": reducer_replace(summarized) + extras}

    return wrapped
