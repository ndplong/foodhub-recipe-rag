import time
from langchain_core.messages import HumanMessage
from agent import app

def start_culinary_session():
    print("Welcome to your Culinary RAG Assistant!")
    print("Type 'exit' to quit.\n")

    config = {"configurable": {"thread_id": "user_session_01"}}

    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            break

        inputs = {"messages": [HumanMessage(content=user_input)]}

        print("\n--- Processing ---")
        
        node_latencies = {}
        global_start_time = time.perf_counter()
        last_node_time = global_start_time
        final_response = ""

        for output in app.stream(inputs, config=config):
            for key, value in output.items():
                current_time = time.perf_counter()
                node_duration = current_time - last_node_time
                node_latencies[key] = node_duration
                
                last_node_time = current_time 
                
                print(f"-> Node '{key}' completed.")
                
                if key == "generate_response_node" or key == "response_generator":
                    final_response = value["messages"][-1].content

        total_latency = time.perf_counter() - global_start_time

        print("\n" + "="*50)
        print(final_response)
        print("="*50)
        
        print("\n PERFORMANCE SUMMARY:")
        for node_name, duration in node_latencies.items():
            print(f"   - {node_name}: {duration:.2f} seconds")
        print(f"TOTAL TIME: {total_latency:.2f} seconds\n")

if __name__ == "__main__":
    start_culinary_session()