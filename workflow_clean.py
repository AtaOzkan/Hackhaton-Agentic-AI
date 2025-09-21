from langgraph.graph import StateGraph, END
from state_clean import AgentState
from resnet_training import skin_classification_node
from node_clean import analyzer, context_formatter_node, fitness_predictor_node, fitness_answer_node, optimize_query_node, skin_answer_node, rag_answer_node, rag_query_node, llm_router_agent, fitness_info_collector_node, fill_user_info_node, REQUIRED_FIELDS, tavily_agent_node, tavily_search_agent

# Create the state graph for our agent
graph = StateGraph(AgentState)

# Add all nodes to the graph
graph.add_node("fitness_predict", fitness_predictor_node)
graph.add_node("fitness_info", fitness_info_collector_node)
graph.add_node("fill_user_info", fill_user_info_node)
graph.add_node("fitness_answer", fitness_answer_node)
graph.add_node("skin_classify", skin_classification_node)
graph.add_node("skin_answer", skin_answer_node)
graph.add_node("rag_query", rag_query_node)
graph.add_node("rag_answer", rag_answer_node)
graph.add_node("router", llm_router_agent)
graph.add_node("optimizer", optimize_query_node)
graph.add_node("search", tavily_search_agent)
graph.add_node("context_formatter", context_formatter_node)
graph.add_node("analyzer", analyzer)
graph.add_node("tavily_agent", tavily_agent_node)


# Set the router as the entry point
graph.set_entry_point("router")

# Add conditional edges from the router based on the route decision
graph.add_conditional_edges("router", lambda s: s["route"], {
    "fitness": "fitness_info",
    "skin": "skin_classify",
    "rag": "optimizer"
})

# Define a simple condition function for fitness info collection
def should_continue_fitness_collection(state):
    """Check if we need to collect more fitness info or can proceed to prediction."""
    user_info = state.get("user_info", {})
    if all(field in user_info and user_info[field] is not None for field in REQUIRED_FIELDS):
        print("🟢 All fields present, routing to fitness_predict")
        return "fitness_predict"
    else:
        print("🟠 Missing fields, routing to fill_user_info node")
        return "fill_user_info"

# Add conditional edges from fitness_info based on whether all info is collected
graph.add_conditional_edges(
    "fitness_info", 
    should_continue_fitness_collection,
    {
        "fill_user_info": "fill_user_info",
        "fitness_predict": "fitness_predict"
    }
)

# Add edge from fill_user_info to fitness_predict
graph.add_edge("fill_user_info", "fitness_predict")

# Add remaining edges in the fitness and skin workflows
graph.add_edge("fitness_predict", "fitness_answer")
graph.add_edge("fitness_answer", END)

# Add conditional edge from skin_classify to analyzer
graph.add_edge("skin_classify", "analyzer")

# Define analyzer routing function
def analyze_confidence_routing(state):
    """Route based on confidence threshold"""
    if state.get("route_to_end", False):
        print(f"🔴 Low confidence detected: {state.get('confidence', 0):.2f}. Routing to END.")
        return END
    else:
        print(f"🟢 High confidence detected: {state.get('confidence', 0):.2f}. Continuing to tavily_agent.")
        return "tavily_agent"

# Add conditional edges from analyzer based on confidence threshold
graph.add_conditional_edges(
    "analyzer", 
    analyze_confidence_routing,
    {
        "tavily_agent": "tavily_agent",
        END: END
    }
)

# Complete the skin workflow
graph.add_edge("tavily_agent", "skin_answer")
graph.add_edge("skin_answer", END)



# Update RAG workflow to allow parallel execution
# For older versions of LangGraph, we need to use a different approach

# Add individual edges from optimizer to both parallel nodes
graph.add_edge("optimizer", "search")
graph.add_edge("optimizer", "rag_query")

# Both search and rag_query feed into context_formatter
# Add direct edges from both parallel branches to the context formatter
# (Node "context_formatter" is already added at the beginning of the file)
graph.add_edge("search", "context_formatter")
graph.add_edge("rag_query", "context_formatter")

# Complete the RAG workflow
graph.add_edge("context_formatter", "rag_answer")
graph.add_edge("rag_answer", END)

# Compile the graph
app = graph.compile()