from langgraph.graph import StateGraph, START, END
from rag.components.nodes import (
    classify_turn_node,
    companion_response_node,
    extract_constraints_node,
    retrieve_recipes_node,
    reorder_candidates_node,
    candidate_reply_node,
    bind_selected_recipe_node,
    calculate_nutrition_node,
    scale_servings_node,
    scale_macros_node,
    modify_recipe_node,
    generate_response_node,
    summarize_memory_node,
    translate_to_english_node,
    translate_to_user_lang_node,
    validate_recipe_node,
)
from rag.components.state import SystemState
from langgraph.checkpoint.memory import MemorySaver

workflow = StateGraph(SystemState)
memory = MemorySaver()

workflow.add_node("eng_translation", translate_to_english_node)
workflow.add_node("classify_turn", classify_turn_node)
workflow.add_node("companion_response", companion_response_node)
workflow.add_node("extract_constraints", extract_constraints_node)
workflow.add_node("recipe_retrieval", retrieve_recipes_node)
workflow.add_node("reorder_candidates", reorder_candidates_node)
workflow.add_node("candidate_reply", candidate_reply_node)
workflow.add_node("bind_recipe", bind_selected_recipe_node)
workflow.add_node("nutrition_engine", calculate_nutrition_node)
workflow.add_node("scale_servings", scale_servings_node)
workflow.add_node("scale_macros", scale_macros_node)
workflow.add_node("modification_engine", modify_recipe_node)
workflow.add_node("validate_recipe", validate_recipe_node)
workflow.add_node("response_generator", generate_response_node)
workflow.add_node("user_translation", translate_to_user_lang_node)
workflow.add_node("conversation_summarizer", summarize_memory_node)


def route_from_turn(state: SystemState):
    action = state.get("turn_action") or "gather_more"
    if action in ("gather_more", "discuss", "new_search"):
        return "companion_response"
    if action == "modify":
        has_bound = bool((state.get("current_recipe") or {}).get("Recipe Name"))
        has_sel = bool(state.get("selected_name_or_index"))
        candidates = state.get("candidate_recipes") or []
        if has_bound or has_sel or candidates:
            return "bind_recipe"
        return "companion_response"
    if action == "select_recipe":
        return "bind_recipe"
    if action == "run_basic_rag":
        return "extract_constraints"
    return "companion_response"


def route_after_bind(state: SystemState):
    mode = state.get("mode")
    action = state.get("turn_action")
    recipe = state.get("current_recipe") or {}
    if mode == "clarify" or action == "gather_more" or not recipe.get("Recipe Name"):
        return "companion_response"
    # Always extract latest constraints, then nutrition (needed before modify)
    return "extract_constraints_bound"


def route_after_bound_extract(state: SystemState):
    """After binding a recipe and extracting constraints."""
    if state.get("mode") == "modify" and state.get("current_recipe_ingredients"):
        return "modification_engine"
    return "nutrition_engine"


def route_after_servings(state: SystemState):
    if not state.get("current_recipe"):
        return "scale_macros"

    # Companion rule: never auto-modify on detail / selection path
    if state.get("mode") == "modify":
        return "modification_engine"

    print("--- ROUTER: detail/select path — skip auto-modify, scale macros ---")
    return "scale_macros"


def route_after_macros(state: SystemState):
    if state.get("mode") == "modify":
        return "validate_recipe"
    return "response_generator"


# --- GRAPH EDGES ---

workflow.add_edge(START, "classify_turn")

workflow.add_conditional_edges(
    "classify_turn",
    route_from_turn,
    {
        "companion_response": "companion_response",
        "extract_constraints": "extract_constraints",
        "bind_recipe": "bind_recipe",
    },
)

workflow.add_edge("companion_response", "conversation_summarizer")

# Basic RAG candidate path (no nutrition / modify)
workflow.add_edge("extract_constraints", "recipe_retrieval")
workflow.add_edge("recipe_retrieval", "reorder_candidates")
workflow.add_edge("reorder_candidates", "candidate_reply")
workflow.add_edge("candidate_reply", "conversation_summarizer")

# Bind → extract (bound) → nutrition or modify
workflow.add_conditional_edges(
    "bind_recipe",
    route_after_bind,
    {
        "companion_response": "companion_response",
        "extract_constraints_bound": "extract_constraints_bound",
    },
)

# Separate extract node instance so basic-rag extract does not collide routing
workflow.add_node("extract_constraints_bound", extract_constraints_node)

workflow.add_conditional_edges(
    "extract_constraints_bound",
    route_after_bound_extract,
    {
        "modification_engine": "modification_engine",
        "nutrition_engine": "nutrition_engine",
    },
)

workflow.add_edge("nutrition_engine", "scale_servings")

workflow.add_conditional_edges(
    "scale_servings",
    route_after_servings,
    {
        "modification_engine": "modification_engine",
        "scale_macros": "scale_macros",
    },
)

workflow.add_edge("modification_engine", "scale_macros")

workflow.add_conditional_edges(
    "scale_macros",
    route_after_macros,
    {
        "validate_recipe": "validate_recipe",
        "response_generator": "response_generator",
    },
)

workflow.add_edge("validate_recipe", "response_generator")
workflow.add_edge("response_generator", "conversation_summarizer")
workflow.add_edge("conversation_summarizer", END)

app = workflow.compile(checkpointer=memory)
