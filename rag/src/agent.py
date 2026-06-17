from langgraph.graph import StateGraph, START, END
from rag.src.components.nodes import *
from rag.src.components.state import SystemState
from langgraph.checkpoint.memory import MemorySaver

workflow = StateGraph(SystemState)
memory = MemorySaver()

workflow.add_node("intent_extraction", extract_intent_node)
workflow.add_node("recipe_retrieval", retrieve_recipes_node)
workflow.add_node("nutrition_engine", calculate_nutrition_node)
workflow.add_node("modification_engine", modify_recipe_node)
workflow.add_node("response_generator", generate_response_node)
workflow.add_node("conversation_summarizer", summarize_memory_node)
workflow.add_node("eng_translation", translate_to_english_node)
workflow.add_node("user_translation", translate_to_user_lang_node)

def route_intent(state: SystemState):
    has_recipe = bool(state.get("current_recipe")) or bool(state.get("current_recipe_ingredients"))
    """
    Router logic.
    - suggest
    - modify
    - clarify
    """
    if state["mode"] == "modify" and not has_recipe:
        print("--- ROUTER OVERRIDE: Forced 'suggest' because no recipe is loaded ---")
        return "recipe_retrieval"
    if state["mode"] == "suggest":
        return "recipe_retrieval"
    elif state["mode"] == "modify":
        if has_recipe:
            return "modification_engine"
        return "response_generator"
    else:
        return "response_generator"

# workflow.add_edge(START, "eng_translation")

# workflow.add_edge("eng_translation", "intent_extraction")

workflow.add_edge(START, "intent_extraction")

workflow.add_conditional_edges(
    "intent_extraction", 
    route_intent,
    {
        "recipe_retrieval": "recipe_retrieval",
        "response_generator": "response_generator",
        "modification_engine": "modification_engine"
    }
)

workflow.add_edge("recipe_retrieval", "nutrition_engine")
workflow.add_edge("nutrition_engine", "response_generator")
workflow.add_edge("modification_engine", "response_generator")
# workflow.add_edge("response_generator", "user_translation")
# workflow.add_edge("user_translation", "conversation_summarizer")
workflow.add_edge("response_generator", "conversation_summarizer")
workflow.add_edge("conversation_summarizer", END)

# app = workflow.compile()
app = workflow.compile(checkpointer=memory)