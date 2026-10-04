from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from rag.components.context import (
    apply_graph_state,
    dicts_to_messages,
    messages_to_dicts,
    snapshot_graph_state,
)
from rag.components.prompts import profile_refine_prompt, welcome_prompt
from rag.components.models import small_llm
from rag.components.language import is_vietnamese, normalize_language_code, translate_texts
from rag.components.profile import parse_user_profile
from rag.components.state import UserProfile

logger = logging.getLogger(__name__)

_REFINE_MAX_MESSAGES = 40


def _thread_id(payload: dict[str, Any]) -> str:
    thread_id = payload.get("session_id")
    if not thread_id:
        raise ValueError("session_id is required")
    return str(thread_id)


def _build_user_profile(payload: dict[str, Any]) -> dict[str, Any]:
    """Prefer nested user_profile (FoodHub contract); fall back to legacy flat keys."""
    nested = payload.get("user_profile")
    raw: dict[str, Any] = dict(nested) if isinstance(nested, dict) else {}

    if not raw.get("dietary_restrictions") and payload.get("dietary_restrictions"):
        raw["dietary_restrictions"] = payload.get("dietary_restrictions")
    if not raw.get("primary_goal") and payload.get("primary_goal"):
        raw["primary_goal"] = payload.get("primary_goal")

    return parse_user_profile(raw).model_dump()


def _known_info(payload: dict[str, Any]) -> dict[str, Any]:
    profile = _build_user_profile(payload)
    ingredients = [
        str(x).strip()
        for x in (payload.get("ingredients") or [])
        if str(x).strip()
    ]
    return {
        **profile,
        "ingredients": ingredients,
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
    human_indexes = [i for i, msg in enumerate(history) if isinstance(msg, HumanMessage)]
    user_pieces = [str(history[i].content or "") for i in human_indexes]
    include_message = bool(user_text) and selected_option_index is None
    if include_message:
        user_pieces.append(user_text)
    if is_vietnamese(reply_language) and user_pieces:
        translated_users = translate_texts(user_pieces, reply_language, "English")
        for index, text in zip(human_indexes, translated_users):
            history[index] = HumanMessage(content=text)
        if include_message:
            user_text = translated_users[len(human_indexes)]
    inputs = apply_graph_state(payload.get("graph_state") or {})
    inputs.update(
        {
            "user_profile": profile,
            "user_id": payload.get("user_id"),
            "user_language": reply_language,
            "behavioral_preferences": payload.get("behavioral_preferences") or {},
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
    if known.get("dietary_restrictions"):
        known_lines.append(
            f"- Dietary restrictions: {', '.join(known['dietary_restrictions'])}"
        )
    if known.get("primary_goal"):
        known_lines.append(
            f"- Primary goal: {str(known['primary_goal']).replace('_', ' ')}"
        )
    if known.get("cooking_skill"):
        known_lines.append(f"- Cooking skill: {known['cooking_skill']}")
    if known.get("excluded_ingredients"):
        known_lines.append(
            f"- Allergies / excluded: {', '.join(known['excluded_ingredients'])}"
        )
    if known.get("favorite_foods"):
        known_lines.append(f"- Favorite foods: {', '.join(known['favorite_foods'])}")
    if known.get("disliked_ingredients"):
        known_lines.append(
            f"- Disliked ingredients: {', '.join(known['disliked_ingredients'])}"
        )
    if known.get("ingredients"):
        known_lines.append(
            f"- Available ingredients: {', '.join(known['ingredients'])}"
        )
    known_info_str = (
        "\n".join(known_lines) if known_lines else "(No preferences provided yet.)"
    )

    reply = (
        welcome_prompt | small_llm
    ).invoke({
        "known_info_str": known_info_str,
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
        "reply": translate_texts([reply], reply_language, "Vietnamese")[0],
        "phase": "gather",
        "known_info": known,
        **_context_payload(state),
    }


def _recipe_reasons(state: dict[str, Any]) -> list[dict[str, str]]:
    recipes = state.get("candidate_recipes") or state.get("retrieved_recipes") or []
    reasons: list[dict[str, str]] = []
    for recipe in recipes:
        if not isinstance(recipe, dict):
            continue
        reason = recipe.get("recommendation_reason")
        recipe_id = recipe.get("recipe_id") or recipe.get("RecipeId")
        if not reason or recipe_id is None:
            continue
        reasons.append({"recipe_id": str(recipe_id), "reason": str(reason)})
    return reasons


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
                "reply": translate_texts(
                    ["That option isn't available anymore — here are the current choices again."],
                    payload.get("language") or payload.get("user_language"),
                    "Vietnamese",
                )[0],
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
    reply = translate_texts([_last_ai_text(state)], inputs.get("user_language"), "Vietnamese")[0]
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
        "recipe_reasons": _recipe_reasons(state),
        **_context_payload(state),
    }


def _format_refine_conversation(history: list[Any]) -> str:
    lines: list[str] = []
    for item in history[-_REFINE_MAX_MESSAGES:]:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip().lower()
        content = str(item.get("content") or "").strip()
        if role not in {"user", "assistant"} or not content:
            continue
        lines.append(f"{role.upper()}: {content}")
    return "\n".join(lines)


def run_profile_refine(payload: dict[str, Any]) -> dict[str, Any]:
    """Propose an updated UserProfile from a previous session (no persistence)."""
    current = _build_user_profile(payload)
    conversation_str = _format_refine_conversation(payload.get("conversation_history") or [])
    if not conversation_str:
        return {"user_profile": current}

    try:
        chain = profile_refine_prompt | small_llm.with_structured_output(UserProfile)
        result = chain.invoke(
            {
                "current_profile_json": json.dumps(current, ensure_ascii=False),
                "conversation_str": conversation_str,
            }
        )
    except Exception:
        logger.exception(
            "Profile refine LLM failed for session=%s", payload.get("session_id")
        )
        return {"user_profile": current}

    raw = result.model_dump() if isinstance(result, UserProfile) else dict(result or {})
    proposed = parse_user_profile(raw).model_dump()

    # Allergies are hard constraints: the refine may add items but never drop them.
    proposed["excluded_ingredients"] = list(
        dict.fromkeys(
            [
                *current.get("excluded_ingredients", []),
                *proposed.get("excluded_ingredients", []),
            ]
        )
    )

    print(
        f"--- PROFILE REFINE: session_id={payload.get('session_id')} | "
        f"changed={[k for k in proposed if proposed.get(k) != current.get(k)]} ---"
    )
    return {"user_profile": proposed}

