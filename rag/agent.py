from langgraph.graph import StateGraph, START, END
from rag.components.nodes import (
    classify_intent_node,
    extract_constraints_node,
    retrieve_recipes_node,
    select_recipe_node,
    calculate_nutrition_node,
    scale_servings_node,
    scale_macros_node,
    modify_recipe_node,
    generate_response_node,
    summarize_memory_node,
    translate_to_english_node,
    translate_to_user_lang_node,
    validate_recipe_node
)
from rag.components.state import SystemState
from langgraph.checkpoint.memory import MemorySaver

workflow = StateGraph(SystemState)
memory = MemorySaver()

workflow.add_node("eng_translation", translate_to_english_node)
workflow.add_node("classify_intent", classify_intent_node)
workflow.add_node("extract_constraints", extract_constraints_node)
workflow.add_node("recipe_retrieval", retrieve_recipes_node)
workflow.add_node("select_recipe", select_recipe_node)
workflow.add_node("nutrition_engine", calculate_nutrition_node)
workflow.add_node("scale_servings", scale_servings_node)
workflow.add_node("scale_macros", scale_macros_node)
workflow.add_node("modification_engine", modify_recipe_node)
workflow.add_node("validate_recipe", validate_recipe_node)
workflow.add_node("response_generator", generate_response_node)
workflow.add_node("user_translation", translate_to_user_lang_node)
workflow.add_node("conversation_summarizer", summarize_memory_node)


# --- ROUTING LOGIC ---

def route_from_intent(state: SystemState):
    """Decides if we need to search databases or just chat."""
    mode = state.get("mode")
    if mode in ["suggest", "modify"]:
        return "extract_constraints"
    return "response_generator" 

def route_from_constraints(state: SystemState):
    """Decides if we are looking for a new recipe or modifying an existing one."""
    mode = state.get("mode")
    has_recipe = bool(state.get("current_recipe")) or bool(state.get("current_recipe_ingredients"))
    
    if mode == "modify" and not has_recipe:
        print("--- ROUTER OVERRIDE: Forced 'suggest' because no recipe is loaded ---")
        return "recipe_retrieval"
        
    if mode == "suggest":
        return "recipe_retrieval"
    else:
        return "modification_engine"

def route_after_servings(state: SystemState):
    if not state.get("current_recipe"):
        return "scale_macros"

    if state.get("mode") == "modify":
        return "modification_engine"

    current_nutri = state.get("total_nutrition", {}).get("per_serving", {})
    current_cal = current_nutri.get("Calories (kcal)", 0)
    current_pro = current_nutri.get("Protein (g)", 0)
    current_carbs = current_nutri.get("Carbohydrates (g)", 0)
    target_cal = state.get("target_calories")
    target_pro = state.get("target_protein")
    target_carbs = state.get("target_carbs")

    if current_cal == 0:
        return "scale_macros"

    # Check each target for extreme deviation
    if target_cal:
        if not (0.6 <= target_cal / current_cal <= 1.5):
            print(f"--- ROUTER: Calorie scaling extreme, routing to modification ---")
            return "modification_engine"

    if target_pro and current_pro > 0:
        if not (0.6 <= target_pro / current_pro <= 1.5):
            print(f"--- ROUTER: Protein scaling extreme, routing to modification ---")
            return "modification_engine"

    if target_carbs:
        if current_carbs > 0 and not (0.6 <= target_carbs / current_carbs <= 1.5):
            print(f"--- ROUTER: Carb scaling extreme, routing to modification ---")
            return "modification_engine"

    print("--- ROUTER: All targets within safe range, routing to macro scaling ---")
    return "scale_macros"

# --- GRAPH EDGES ---

# 1. Start by translating the user's input to English
# workflow.add_edge(START, "eng_translation")
# workflow.add_edge("eng_translation", "classify_intent")
workflow.add_edge(START, "classify_intent")

# 2. Intent Routing
workflow.add_conditional_edges(
    "classify_intent", 
    route_from_intent,
    {
        "extract_constraints": "extract_constraints",
        "response_generator": "response_generator"
    }
)

# 3. Constraints & Retrieval
workflow.add_conditional_edges(
    "extract_constraints", 
    route_from_constraints,
    {
        "recipe_retrieval": "recipe_retrieval",
        "modification_engine": "modification_engine"
    }
)

workflow.add_edge("recipe_retrieval", "select_recipe")
workflow.add_edge("select_recipe", "nutrition_engine")
workflow.add_edge("nutrition_engine", "scale_servings")

# 4. Routing to Mods vs Macros
workflow.add_conditional_edges(
    "scale_servings",
    route_after_servings,
    {
        "modification_engine": "modification_engine",
        "scale_macros": "scale_macros"
    }
)

# 5. Modification flows to macros, then to validation
workflow.add_edge("modification_engine", "scale_macros")
workflow.add_edge("scale_macros", "validate_recipe")

workflow.add_edge("validate_recipe", "response_generator")

# 7. Final Output Pipeline (Generate -> Translate back to User -> Summarize -> End)
workflow.add_edge("response_generator", "conversation_summarizer")
# workflow.add_edge("response_generator", "user_translation")
# workflow.add_edge("user_translation", "conversation_summarizer")
workflow.add_edge("conversation_summarizer", END)

app = workflow.compile(checkpointer=memory)