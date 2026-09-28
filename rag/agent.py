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
    propose_modifications_node,
    modification_options_reply_node,
    apply_modification_node,
    generate_response_node,
    summarize_memory_node,
    validate_recipe_node,
    has_ingredient_modification_intent,
    is_servings_only_turn,
)
from rag.components.state import SystemState, MAX_MODIFICATION_RETRIES

workflow = StateGraph(SystemState)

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
workflow.add_node("propose_modifications", propose_modifications_node)
workflow.add_node("modification_options_reply", modification_options_reply_node)
workflow.add_node("apply_modification", apply_modification_node)
workflow.add_node("validate_recipe", validate_recipe_node)
workflow.add_node("response_generator", generate_response_node)
workflow.add_node("conversation_summarizer", summarize_memory_node)


def route_from_turn(state: SystemState):
    action = state.get("turn_action") or "gather_more"
    if action in ("gather_more", "discuss", "new_search"):
        return "companion_response"
    if action == "modify":
        has_bound = bool((state.get("current_recipe") or {}).get("RecipeName"))
        has_sel = bool(state.get("selected_name_or_index"))
        candidates = state.get("candidate_recipes") or []
        if has_bound or candidates:
            return "bind_recipe"
        if has_sel:
            return "extract_constraints"
        return "companion_response"
    if action == "select_recipe":
        return "bind_recipe"
    if action == "run_basic_rag":
        return "extract_constraints"
    if action == "select_modification":
        return "apply_modification"
    return "companion_response"

def route_after_search(state: SystemState):
    """A plain search always shows the candidate list. A modify request that named
    a dish but had nothing bound/searched yet (see route_from_turn) skips the list —
    bind_recipe resolves the name against what was just found and continues straight
    into the modify pipeline."""
    if state.get("turn_action") == "modify" and state.get("selected_name_or_index"):
        return "bind_recipe"
    return "candidate_reply"

def route_after_bind(state: SystemState):
    mode = state.get("mode")
    action = state.get("turn_action")
    recipe = state.get("current_recipe") or {}
    if mode == "clarify" or action == "gather_more" or not recipe.get("RecipeName"):
        return "companion_response"

    latest_text = (state["messages"][-1].content or "").strip() if state.get("messages") else ""
    if action == "select_recipe" and latest_text.isdigit():
        return "nutrition_engine_direct"

    return "extract_constraints_bound"


def route_after_bound_extract(state: SystemState):
    """After binding a recipe and extracting constraints."""
    if (
        state.get("mode") == "modify"
        and state.get("current_recipe_ingredients")
        and has_ingredient_modification_intent(state)
    ):
        return "propose_modifications"
    return "nutrition_engine"


def route_after_servings(state: SystemState):
    if not state.get("current_recipe"):
        return "scale_macros"
    if state.get("mode") == "modify" and has_ingredient_modification_intent(state):
        return "propose_modifications"
    print("--- ROUTER: detail/select/servings-only path — skip auto-modify, scale macros ---")
    return "scale_macros"


def route_after_macros(state: SystemState):
    if state.get("mode") == "modify" and not is_servings_only_turn(state):
        return "validate_recipe"
    return "response_generator"

def route_after_apply(state: SystemState):
    """
    If pending_modification_options is still populated, it means the user's
    selection was ambiguous — route back through the options-reply node
    (not conversation_summarizer directly) so it's a real, traceable graph step.
    """
    if state.get("pending_modification_options"):
        return "modification_options_reply"
    return "scale_macros"

def route_after_propose(state: SystemState):
    if state.get("propose_failed"):
        retry_count = state.get("modification_retry_count", 0) or 0
        if retry_count < MAX_MODIFICATION_RETRIES:
            return "retry"
        return "failed"
    options = state.get("pending_modification_options") or []
    retry_count = state.get("modification_retry_count", 0) or 0
    if retry_count > 0 or len(options) == 1:
        return "apply_modification"
    return "modification_options_reply"

def route_after_validate(state: SystemState):
    if state.get("validation_passed", True):
        return "response_generator"
    retry_count = state.get("modification_retry_count", 0) or 0
    if state.get("mode") == "modify" and retry_count < MAX_MODIFICATION_RETRIES:
        return "propose_modifications"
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
        "apply_modification": "apply_modification",
    },
)

workflow.add_edge("companion_response", "conversation_summarizer")

# Basic RAG candidate path (no nutrition / modify)
workflow.add_edge("extract_constraints", "recipe_retrieval")
workflow.add_edge("recipe_retrieval", "reorder_candidates")
workflow.add_conditional_edges(
    "reorder_candidates",
    route_after_search,
    {
        "bind_recipe": "bind_recipe",
        "candidate_reply": "candidate_reply",
    },
)
workflow.add_edge("candidate_reply", "conversation_summarizer")

# Bind → extract (bound) → nutrition or modify
workflow.add_conditional_edges(
    "bind_recipe",
    route_after_bind,
    {
        "companion_response": "companion_response",
        "extract_constraints_bound": "extract_constraints_bound",
        "nutrition_engine_direct": "nutrition_engine",
    },
)

# Separate extract node instance so basic-rag extract does not collide routing
workflow.add_node("extract_constraints_bound", extract_constraints_node)

workflow.add_conditional_edges(
    "extract_constraints_bound",
    route_after_bound_extract,
    {
        "propose_modifications": "propose_modifications",
        "nutrition_engine": "nutrition_engine",
    },
)

workflow.add_edge("nutrition_engine", "scale_servings")

workflow.add_conditional_edges(
    "scale_servings",
    route_after_servings,
    {
        "propose_modifications": "propose_modifications",
        "scale_macros": "scale_macros",
    },
)

# workflow.add_edge("modification_engine", "scale_macros")

workflow.add_conditional_edges(
    "scale_macros",
    route_after_macros,
    {
        "validate_recipe": "validate_recipe",
        "response_generator": "response_generator",
    },
)

workflow.add_conditional_edges(
    "propose_modifications",
    route_after_propose,
    {
        "apply_modification": "apply_modification",
        "modification_options_reply": "modification_options_reply",
        "retry": "propose_modifications",
        "failed": "response_generator",
    },
)

workflow.add_edge("modification_options_reply", "conversation_summarizer")

workflow.add_conditional_edges(
    "apply_modification",
    route_after_apply,
    {
        "modification_options_reply": "modification_options_reply",
        "scale_macros": "scale_macros",
    },
)

workflow.add_conditional_edges(
    "validate_recipe",
    route_after_validate,
    {
        "propose_modifications": "propose_modifications",
        "response_generator": "response_generator",
    },
)

workflow.add_edge("response_generator", "conversation_summarizer")
workflow.add_edge("conversation_summarizer", END)

app = workflow.compile()