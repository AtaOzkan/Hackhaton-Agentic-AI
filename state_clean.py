import operator
from typing import Annotated, TypedDict, Dict, List, Any

def reduce_fn(a, b):
    """Return the most recent value.
    In LangGraph parallel execution, reducer functions need to have the signature (a, b) -> c,
    where a is the accumulated value and b is the next value.
    """
    return b  # Return the latest value (b)

def combine_contexts(a, b):
    """Combine multiple context strings.
    In LangGraph parallel execution, reducer functions need to have the signature (a, b) -> c,
    where a is the accumulated value and b is the next value.
    """
    if not a and not b:
        return None
    if not a:
        return b
    if not b:
        return a
    return f"{a}\n\n{b}"

class AgentState(TypedDict):
    """
    TypedDict representing the state used throughout the workflow.
    
    Attributes:
        query: The user's input query text
        parallel_query: Query stored for parallel execution branches
        optimized_query: Optimized version of the query for improved retrieval
        image_path: Optional path to an image file for skin analysis
        user_info: Dictionary containing user fitness information
        prediction: Integer representing fitness prediction (0=not fit, 1=fit)
        classification: String representing skin condition classification
        confidence: Float representing confidence score of skin classification
        research_context: String containing RAG retrieval context for first aid questions
        tavily_context: String containing web search results from Tavily
        final_context: Combined context from RAG and Tavily for answer generation
        answer: String containing the final answer to return to the user
        done: Boolean indicating if the workflow is complete
        route: String indicating which route to take
        search_results: Search results from Tavily
        db_results: Results from RAG database query
    """
    query: Annotated[str, reduce_fn]
    parallel_query: Annotated[str, reduce_fn] 
    optimized_query: Annotated[str, reduce_fn]
    image_path: Annotated[str | None, reduce_fn]  # Added reducer for parallel execution
    user_info: Annotated[dict | None, reduce_fn]  # Added reducer for parallel execution
    prediction: Annotated[int | None, reduce_fn]  # Added reducer for parallel execution
    classification: Annotated[str | None, reduce_fn]  # Added reducer for parallel execution
    confidence: Annotated[float | None, reduce_fn]  # Added reducer for parallel execution
    research_context: Annotated[str | None, combine_contexts]
    tavily_context: Annotated[str | None, combine_contexts]
    final_context: Annotated[str | None, reduce_fn]
    answer: Annotated[str | None, reduce_fn]  # Added reducer for parallel execution
    done: Annotated[bool | None, reduce_fn]  # Added reducer for parallel execution
    route: Annotated[str | None, reduce_fn]  # Added reducer for parallel execution
    search_results: Annotated[Dict[str, Any] | None, reduce_fn]  # Added reducer for parallel execution
    db_results: Annotated[Dict[str, Any] | None, reduce_fn]  # Added reducer for parallel execution