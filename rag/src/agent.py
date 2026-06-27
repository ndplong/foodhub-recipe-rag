from langgraph.graph import StateGraph, START, END
from rag.src.components.nodes import (
    classify_intent_node,
    extract_constraints_node,
    retrieve_recipes_node,
    select_recipe_node,
    calculate_nutrition_node,
    scale_recipe_node,
    modify_recipe_node,
    generate_response_node,
    summarize_memory_node,
    translate_to_english_node,
    translate_to_user_lang_node
)
from rag.src.components.state import SystemState
from langgraph.checkpoint.memory import MemorySaver

workflow = StateGraph(SystemState)
memory = MemorySaver()

workflow.add_node("classify_intent", classify_intent_node)
workflow.add_node("extract_constraints", extract_constraints_node)
workflow.add_node("recipe_retrieval", retrieve_recipes_node)
workflow.add_node("select_recipe", select_recipe_node)
workflow.add_node("nutrition_engine", calculate_nutrition_node)
workflow.add_node("scale_recipe", scale_recipe_node)
workflow.add_node("modification_engine", modify_recipe_node)
workflow.add_node("response_generator", generate_response_node)
workflow.add_node("conversation_summarizer", summarize_memory_node)

workflow.add_node("eng_translation", translate_to_english_node)
workflow.add_node("user_translation", translate_to_user_lang_node)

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

def route_from_scaling(state: SystemState):
    """Checks if mathematical scaling was enough, or if we need LLM substitutions."""
    if state.get("mode") == "modify":
        print("--- ROUTER FLAG: Auto-scaling limits exceeded. Routing to LLM modification ---")
        return "modification_engine"
    return "response_generator"

workflow.add_edge(START, "classify_intent")

workflow.add_conditional_edges(
    "classify_intent", 
    route_from_intent,
    {
        "extract_constraints": "extract_constraints",
        "response_generator": "response_generator"
    }
)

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
workflow.add_edge("nutrition_engine", "scale_recipe")

workflow.add_conditional_edges(
    "scale_recipe",
    route_from_scaling,
    {
        "modification_engine": "modification_engine",
        "response_generator": "response_generator"
    }
)

workflow.add_edge("modification_engine", "response_generator")
workflow.add_edge("response_generator", "conversation_summarizer")
workflow.add_edge("conversation_summarizer", END)

# app = workflow.compile(checkpointer=memory)
app = workflow.compile()