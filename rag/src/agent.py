from langgraph.graph import StateGraph, START, END
from components.nodes import *
from components.state import SystemState
from langgraph.checkpoint.memory import MemorySaver

workflow = StateGraph(SystemState)
memory = MemorySaver()

workflow.add_node("intent_extraction", extract_intent_node)
workflow.add_node("recipe_retrieval", retrieve_recipes_node)
workflow.add_node("nutrition_engine", calculate_nutrition_node)
workflow.add_node("modification_engine", modify_recipe_node)
workflow.add_node("response_generator", generate_response_node)
workflow.add_node("conversation_summarizer", summarize_memory_node)

def route_intent(state: SystemState):
    """
    Router logic.
    - suggest
    - modify
    - clarify
    """
    if state["mode"] == "suggest":
        return "recipe_retrieval"
    elif state["mode"] == "modify":
        return "modification_engine"
    else:
        return "response_generator"

workflow.set_entry_point("intent_extraction")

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
workflow.add_edge("response_generator", "conversation_summarizer")
workflow.add_edge("conversation_summarizer", END)

app = workflow.compile(checkpointer=memory)