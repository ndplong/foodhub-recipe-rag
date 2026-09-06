import time
import uuid

from rag_service import run_chat, run_welcome


def start_culinary_session(session_id: str = "default_session"):
    print(f"Welcome to your Culinary RAG Assistant! (Session: {session_id})")
    print("Type 'exit' to quit.\n")

    welcome = run_welcome(
        {
            "session_id": session_id,
            "dietary_restrictions": [],
            "primary_goal": None,
            "ingredients": [],
        }
    )
    conversation_history = welcome.get("summarized_messages") or []
    graph_state = welcome.get("graph_state") or {}
    print(welcome.get("reply") or "")
    print()

    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            break

        print("\n--- Processing ---")
        global_start_time = time.perf_counter()
        result = run_chat(
            {
                "session_id": session_id,
                "message": user_input,
                "conversation_history": conversation_history,
                "graph_state": graph_state,
            }
        )
        conversation_history = result.get("summarized_messages") or conversation_history
        graph_state = result.get("graph_state") or graph_state
        total_latency = time.perf_counter() - global_start_time

        print("\n" + "=" * 50)
        print(result.get("reply") or "")
        print("=" * 50)
        print(f"TOTAL TIME: {total_latency:.2f} seconds\n")


if __name__ == "__main__":
    random_session = str(uuid.uuid4())
    start_culinary_session(session_id=random_session)
