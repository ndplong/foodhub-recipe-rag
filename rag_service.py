from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from rag.components.context import (
    apply_graph_state,
    dicts_to_messages,
    messages_to_dicts,
    snapshot_graph_state,
)
from rag.components.prompts import welcome_prompt
from rag.components.models import small_llm
from rag.components.language import normalize_language_code, reply_language_name


def _thread_id(payload: dict[str, Any]) -> str:
    thread_id = payload.get("session_id")
    if not thread_id:
        raise ValueError("session_id is required")
    return str(thread_id)


def _build_user_profile(payload: dict[str, Any]) -> dict[str, Any]:
    dietary = payload.get("dietary_restrictions") or []
    primary_goal = payload.get("primary_goal")
    ingredients = payload.get("ingredients") or []
    preference_parts = []
    if dietary:
        preference_parts.append(f"Dietary restrictions: {', '.join(dietary)}")
    if primary_goal:
        preference_parts.append(f"Primary goal: {primary_goal}")
    if ingredients:
        preference_parts.append(f"Available ingredients: {', '.join(ingredients)}")
    return {
        "preferences": "; ".join(preference_parts) if preference_parts else "None",
        "dietary_restrictions": dietary,
        "primary_goal": primary_goal,
        "ingredients": ingredients,
    }


def _known_info(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "dietary_restrictions": payload.get("dietary_restrictions") or [],
        "primary_goal": payload.get("primary_goal"),
        "ingredients": payload.get("ingredients") or [],
    }


def _last_ai_text(state: dict[str, Any]) -> str:
    messages = state.get("messages") or []
    for msg in reversed(messages):
        content = getattr(msg, "content", None)
        if content and getattr(msg, "type", None) == "ai":
            return content
        if msg.__class__.__name__ == "AIMessage" and content:
            return content
    return ""


def _context_payload(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "summarized_messages": messages_to_dicts(state.get("messages") or []),
        "graph_state": snapshot_graph_state(state),
    }


def _hydrate_chat_inputs(payload: dict[str, Any]) -> dict[str, Any]:
    profile = _build_user_profile(payload)
    reply_language = normalize_language_code(
        payload.get("language") or payload.get("user_language")
    )
    user_text = str(payload.get("message") or "")
    selected_option_index = payload.get("selected_option_index")
    history = dicts_to_messages(payload.get("conversation_history") or [])
    inputs = apply_graph_state(payload.get("graph_state") or {})
    inputs.update(
        {
            "user_profile": profile,
            "user_id": payload.get("user_id"),
            "user_language": reply_language,
        }
    )

    if selected_option_index is not None:
        inputs["messages"] = history + [
            HumanMessage(content=str(selected_option_index))
        ]
        inputs["selected_name_or_index"] = str(selected_option_index)
    else:
        extra = [HumanMessage(content=user_text)] if user_text else []
        inputs["messages"] = history + extra

    if not inputs.get("phase"):
        inputs["phase"] = "gather"
    return inputs


def _invoke_stateless(inputs: dict[str, Any]) -> dict[str, Any]:
    from rag.agent import app as rag_app

    return rag_app.invoke(inputs) or {}


def run_welcome(payload: dict[str, Any]) -> dict[str, Any]:
    thread_id = _thread_id(payload)
    profile = _build_user_profile(payload)
    known = _known_info(payload)
    reply_language = normalize_language_code(
        payload.get("language") or payload.get("user_language")
    )

    known_lines = []
    if known["dietary_restrictions"]:
        known_lines.append(f"- Dietary restrictions: {', '.join(known['dietary_restrictions'])}")
    if known["primary_goal"]:
        known_lines.append(f"- Primary goal: {known['primary_goal']}")
    if known["ingredients"]:
        known_lines.append(f"- Available ingredients: {', '.join(known['ingredients'])}")
    known_info_str = "\n".join(known_lines) if known_lines else "(No preferences provided yet.)"

    reply = (
        welcome_prompt | small_llm
    ).invoke({
        "known_info_str": known_info_str,
        "reply_language": reply_language_name(reply_language),
    }).content.strip()

    state = apply_graph_state({})
    state.update(
        {
            "messages": [AIMessage(content=reply)],
            "user_profile": profile,
            "user_id": payload.get("user_id"),
            "user_language": reply_language,
            "phase": "gather",
            "mode": "clarify",
        }
    )
    print(f"--- WELCOME: session_id={thread_id} | language={reply_language} ---")

    return {
        "session_id": thread_id,
        "reply": reply,
        "phase": "gather",
        "known_info": known,
        **_context_payload(state),
    }


def run_chat(payload: dict[str, Any]) -> dict[str, Any]:
    thread_id = _thread_id(payload)
    user_text = str(payload.get("message") or "")
    selected_option_index = payload.get("selected_option_index")
    graph_state = payload.get("graph_state") or {}
    pending_options = graph_state.get("pending_modification_options") or []

    if selected_option_index is not None:
        if not (1 <= int(selected_option_index) <= len(pending_options)):
            stale = apply_graph_state(graph_state)
            stale["phase"] = "await_modification_selection"
            stale["messages"] = dicts_to_messages(
                payload.get("conversation_history") or []
            )
            return {
                "session_id": thread_id,
                "reply": "That option isn't available anymore — here are the current choices again.",
                "phase": "await_modification_selection",
                "options": pending_options or None,
                **_context_payload(stale),
            }

    inputs = _hydrate_chat_inputs(payload)
    print(
        f"--- RAG DEBUG: session_id={thread_id} | "
        f"stateless=1 | "
        f"language={inputs.get('user_language')} | "
        f"history_turns={len(payload.get('conversation_history') or [])} | "
        f"selected_option_index={selected_option_index!r} | "
        f"message={user_text!r}"
    )

    state = _invoke_stateless(inputs)
    reply = _last_ai_text(state)
    options = state.get("pending_modification_options") or []
    print(
        f"--- RAG OUTPUT DEBUG: phase={state.get('phase')} | "
        f"options_count={len(options)} | "
        f"options_data={options}"
    )

    return {
        "session_id": thread_id,
        "reply": reply,
        "phase": state.get("phase") or "gather",
        "options": state.get("pending_modification_options") or None,
        **_context_payload(state),
    }
