from workflow_clean import app, graph
import sys
import time
from state_clean import AgentState
from fitness_class import FitnessPredictor

def main():
    """Main entry point for the healthcare assistant application with parallel execution support."""
    # Handle command line arguments if provided
    query = None
    image_path = None
    
    if len(sys.argv) > 1:
        query = sys.argv[1]
        # Check for image path as second argument
        if len(sys.argv) > 2:
            image_path = sys.argv[2]
    else:
        # Interactive mode
        print("\n" + "=" * 60)
        print("🩺 Healthcare Assistant with Parallel Execution")
        print("=" * 60)
        
        query = input("Enter your question: ")
        
        # Ask for image path
        img_response = input("Do you want to provide an image? Enter path or press Enter to skip: ")
        if img_response.strip():
            image_path = img_response
    
    # Process the query if provided
    if query:
        print(f"\nQuery: {query}")
        print(f"Image path: {image_path if image_path else 'None'}")
        
        # Initialize state using AgentState for proper parallel execution
        state = AgentState(
            query=query,
            parallel_query=query,  # For parallel execution
            optimized_query="",    # Will be populated during execution
            image_path=image_path,
            user_info={},
            prediction=None,
            classification=None,
            confidence=None,
            research_context=None,
            tavily_context=None,   # For parallel execution
            final_context=None,    # For parallel execution
            answer=None,
            done=False,
            route=None,
            search_results=None,
            db_results=None
        )
        
        print("\n" + "-" * 60)
        print("🔄 Processing your request using parallel execution...")
        print("-" * 60)
        
        start_time = time.time()
        
        try:
            print("🧭 Determining the best way to answer your question...")
            print("🔍 Optimizing your query...")
            print("📚 Researching information from multiple sources in parallel...")
            
            # Use the direct invoke API instead of streaming for better reliability
            print("⏳ Processing... (This may take a moment)")
            result = app.invoke(state)
            
            # Calculate execution time
            execution_time = time.time() - start_time
            
            # Display the final result
            if result and isinstance(result, dict) and "answer" in result and result["answer"]:
                print("\n" + "=" * 60)
                print("📋 Result:")
                print("=" * 60)
                print(result["answer"])
                print("\n" + "-" * 60)
                print(f"✅ Response generated in {execution_time:.2f} seconds using parallel execution")
                print("-" * 60)
            else:
                print("\n" + "=" * 60)
                print("❓ I'm not sure how to help with that query.")
                print("Please try asking about fitness, skin conditions, or first aid.")
                print(f"Debug info: Received result type: {type(result).__name__}")
        
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")
            print("Please try again or use a different query.")
    else:
        print("No query provided. Exiting.")

if __name__ == "__main__":
    main()