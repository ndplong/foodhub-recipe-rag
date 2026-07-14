from __future__ import annotations

import hashlib
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage


def _session_id(task_id: str, conversation_history: list[dict[str, str]]) -> str:
    if not conversation_history:
        return task_id
    seed = "|".join(f"{m['role']}:{m['content']}" for m in conversation_history[:3])
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:24]
    return f"foodhub-{digest}"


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
            }
        )

    return {
        "title": recipe.get("Recipe Name") or recipe.get("title") or "Untitled recipe",
        "ingredients": recipe.get("ingredients") or [],
        "directions": recipe.get("directions") or [],
        "ner": recipe.get("ner") or [],
        "estimated_servings": servings,
        "mapped_ingredients": mapped,
        "dietary_restrictions": recipe.get("dietary_restrictions") or [],
    }


def run_chat(payload: dict[str, Any]) -> dict[str, Any]:
    from rag.agent import app as rag_app

    conversation_history = payload.get("conversation_history") or []
    thread_id = _session_id(payload["task_id"], conversation_history)
    inputs = {
        "messages": _to_messages(conversation_history, payload["message"]),
        "user_profile": _build_user_profile(payload),
    }
    config = {
        "configurable": {
            "thread_id": thread_id,
        }
    }
    print(
        f"--- RAG DEBUG: task_id={payload.get('task_id')} | "
        f"thread_id={thread_id} | "
        f"history_turns={len(conversation_history)} | "
        f"message={payload.get('message')!r}"
    )

    final_response = ""
    current_recipe: dict[str, Any] | None = None

    for output in rag_app.stream(inputs, config=config):
        for _node_name, value in output.items():
            if value.get("messages"):
                final_response = value["messages"][-1].content
            if value.get("current_recipe"):
                current_recipe = value["current_recipe"]

    recipes = [_map_recipe(current_recipe)] if current_recipe else []
    return {
        "task_id": payload["task_id"],
        "reply": final_response,
        "recipes": recipes,
    }
