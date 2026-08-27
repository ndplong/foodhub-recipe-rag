from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from rag.components.prompts import welcome_prompt
from rag.components.models import small_llm
from rag.components.language import normalize_language_code, reply_language_name


def _session_id(task_id: str) -> str:
    """Stable thread id per conversation — client must send a stable task_id."""
    return str(task_id)


def _to_messages(conversation_history: list[dict[str, str]], message: str) -> list:
    messages = []
    for item in conversation_history:
        if item["role"] == "user":
            messages.append(HumanMessage(content=item["content"]))
        else:
            messages.append(AIMessage(content=item["content"]))
    messages.append(HumanMessage(content=message))
    return messages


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


def _map_recipe(recipe: dict[str, Any]) -> dict[str, Any]:
    servings = recipe.get("estimated_servings")
    if servings is None:
        servings = recipe.get("Estimated Servings")
    if servings is not None:
        try:
            servings = int(servings)
            if servings <= 0:
                servings = None
        except (TypeError, ValueError):
            servings = None

    mapped = []
    for item in recipe.get("mapped_ingredients") or []:
        if not isinstance(item, dict):
            continue
        mapped_id = item.get("mapped_id")
        if mapped_id is None:
            continue
        mapped.append(
            {
                "mapped_id": int(mapped_id),
                "mapped_name": str(item.get("mapped_name") or ""),
                "total_grams": float(item.get("total_grams") or 0),
                "grams_per_serving": float(item.get("grams_per_serving") or 0),
                "aisle": item.get("aisle") or None,
            }
        )

    recipe_id = recipe.get("recipe_id")
    if recipe_id is not None:
        recipe_id = str(recipe_id)

    return {
        "recipe_id": recipe_id,
        "title": recipe.get("RecipeName") or recipe.get("title") or "Untitled recipe",
        "ingredients": recipe.get("ingredients") or [],
        "directions": recipe.get("directions") or [],
        "ner": recipe.get("ner") or [],
        "estimated_servings": servings,
        "mapped_ingredients": mapped,
        "dietary_restrictions": recipe.get("dietary_restrictions") or [],
    }


def _recipes_for_response(state: dict[str, Any]) -> list[dict[str, Any]]:
    phase = state.get("phase") or ""
    candidates = state.get("candidate_recipes") or []
    current = state.get("current_recipe") or {}

    if phase in ("await_selection", "suggest_candidates") and candidates:
        return [_map_recipe(r) for r in candidates if isinstance(r, dict)]

    if current and (current.get("RecipeName") or current.get("title")):
        return [_map_recipe(current)]

    if candidates:
        return [_map_recipe(r) for r in candidates if isinstance(r, dict)]

    return []


def _last_ai_text(state: dict[str, Any]) -> str:
    messages = state.get("messages") or []
    for msg in reversed(messages):
        content = getattr(msg, "content", None)
        if content and getattr(msg, "type", None) == "ai":
            return content
        # AIMessage fallback
        if msg.__class__.__name__ == "AIMessage" and content:
            return content
    return ""


def run_welcome(payload: dict[str, Any]) -> dict[str, Any]:
    from rag.agent import app as rag_app

    thread_id = _session_id(payload["task_id"])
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

    config = {"configurable": {"thread_id": thread_id}}
    rag_app.update_state(
        config,
        {
            "messages": [AIMessage(content=reply)],
            "user_profile": profile,
            "user_id": payload.get("user_id"),
            "user_language": reply_language,
            "phase": "gather",
            "candidate_recipes": [],
            "retrieved_recipes": [],
            "ready_for_rag": False,
            "mode": "clarify",
            "current_recipe": {},
            "current_recipe_ingredients": [],
            "total_nutrition": {},
        },
    )

    print(
        f"--- WELCOME: task_id={payload.get('task_id')} | "
        f"thread_id={thread_id} | language={reply_language} ---"
    )

    return {
        "task_id": payload["task_id"],
        "reply": reply,
        "phase": "gather",
        "known_info": known,
        "recipes": [],
    }


def run_chat(payload: dict[str, Any]) -> dict[str, Any]:
    from rag.agent import app as rag_app

    conversation_history = payload.get("conversation_history") or []
    thread_id = _session_id(payload["task_id"])
    config = {"configurable": {"thread_id": thread_id}}
    profile = _build_user_profile(payload)
    reply_language = normalize_language_code(
        payload.get("language") or payload.get("user_language")
    )

    existing = rag_app.get_state(config)
    has_checkpoint = bool(existing.values and existing.values.get("messages"))

    selected_option_index = payload.get("selected_option_index")

    if selected_option_index is not None:
        pending_options = (existing.values or {}).get("pending_modification_options") or []
        if not (1 <= int(selected_option_index) <= len(pending_options)):
            # Out of range / stale selection — don't touch the graph at all.
            return {
                "task_id": payload["task_id"],
                "reply": "That option isn't available anymore — here are the current choices again.",
                "phase": "await_modification_selection",
                "recipes": _recipes_for_response(existing.values or {}),
                "options": pending_options or None,
            }
        inputs: dict[str, Any] = {
            "turn_action": "select_modification",
            "selected_name_or_index": str(selected_option_index),
            "user_profile": profile,
            "user_id": payload.get("user_id"),
            "user_language": reply_language,
        }
    elif has_checkpoint:
        inputs = {
            "messages": [HumanMessage(content=payload["message"])],
            "user_profile": profile,
            "user_id": payload.get("user_id"),
            # Always honor latest ChatRequest.language for this turn
            "user_language": reply_language,
        }
        # Ensure phase default if somehow missing
        if not existing.values.get("phase"):
            inputs["phase"] = "gather"
    else:
        inputs = {
            "messages": _to_messages(conversation_history, payload["message"]),
            "user_profile": profile,
            "user_id": payload.get("user_id"),
            "user_language": reply_language,
            "phase": "gather",
            "candidate_recipes": [],
            "ready_for_rag": False,
        }

    print(
        f"--- RAG DEBUG: task_id={payload.get('task_id')} | "
        f"thread_id={thread_id} | "
        f"checkpoint={has_checkpoint} | "
        f"language={reply_language} | "
        f"history_turns={len(conversation_history)} | "
        f"selected_option_index={selected_option_index!r} | "
        f"message={payload.get('message')!r}"
    )

    rag_app.invoke(inputs, config=config)
    state = rag_app.get_state(config).values or {}

    options = state.get("pending_modification_options") or []
    print(
        f"--- RAG OUTPUT DEBUG: phase={state.get('phase')} | "
        f"options_count={len(options)} | "
        f"options_data={options}"
    )

    return {
        "task_id": payload["task_id"],
        "reply": _last_ai_text(state),
        "phase": state.get("phase") or "gather",
        "recipes": _recipes_for_response(state),
        "options": state.get("pending_modification_options") or None,
    }
