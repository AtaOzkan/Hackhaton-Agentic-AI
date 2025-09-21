"""
Simple LangGraph Workflow Visualizer

This script generates a simple HTML visualization of the LangGraph workflow
without requiring external API calls or dependencies.
"""

from workflow_clean import app, graph
import os
import json

def generate_workflow_diagram():
    """Generate a workflow diagram as an HTML file with embedded Mermaid"""
    # Extract workflow structure from app graph
    # Different versions of LangGraph have different attribute names
    try:
        # First try to get nodes and edges from the internal structure
        # This works with newer versions
        nodes = list(app.graph.nodes.keys())
        
        # Get edges from the graph structure
        direct_edges = []
        conditional_edges = []
        
        # Try to access edges using different attribute patterns
        if hasattr(app.graph, "edges"):
            # Get direct edges from edges attribute
            for source, target in app.graph.edges.items():
                direct_edges.append({"source": source, "target": str(target)})
        
        # Try to access conditional edges
        if hasattr(app.graph, "conditional_edges"):
            # Get conditional edges
            for source, targets in app.graph.conditional_edges.items():
                for condition, target in targets.items():
                    conditional_edges.append({
                        "source": source,
                        "target": str(target),
                        "condition": condition
                    })
    except Exception as e:
        print(f"Warning: Could not extract graph structure automatically: {e}")
        print("Using manual extraction from workflow definition...")
        
        # Fall back to manual extraction from workflow_clean.py
        # This is a simplified representation of the workflow
        nodes = [
            "router", "fitness_info", "fill_user_info", "fitness_predict", 
            "fitness_answer", "skin_classify", "analyzer", "tavily_agent",
            "skin_answer", "optimizer", "search", "rag_query", "context_formatter",
            "rag_answer"
        ]
        
        # Define direct edges manually
        direct_edges = [
            {"source": "fill_user_info", "target": "fitness_predict"},
            {"source": "fitness_predict", "target": "fitness_answer"},
            {"source": "fitness_answer", "target": "END"},
            {"source": "skin_classify", "target": "analyzer"},
            {"source": "tavily_agent", "target": "skin_answer"},
            {"source": "skin_answer", "target": "END"},
            {"source": "optimizer", "target": "search"},
            {"source": "optimizer", "target": "rag_query"},
            {"source": "search", "target": "context_formatter"},
            {"source": "rag_query", "target": "context_formatter"},
            {"source": "context_formatter", "target": "rag_answer"},
            {"source": "rag_answer", "target": "END"}
        ]
        
        # Define conditional edges manually
        conditional_edges = [
            {"source": "router", "target": "fitness_info", "condition": "fitness"},
            {"source": "router", "target": "skin_classify", "condition": "skin"},
            {"source": "router", "target": "optimizer", "condition": "rag"},
            {"source": "fitness_info", "target": "fill_user_info", "condition": "fill_user_info"},
            {"source": "fitness_info", "target": "fitness_predict", "condition": "fitness_predict"},
            {"source": "analyzer", "target": "tavily_agent", "condition": "tavily_agent"},
            {"source": "analyzer", "target": "END", "condition": "END"}
        ]
    
    # Create Mermaid diagram code
    mermaid_code = "graph TD\n"
    
    # Add nodes with styling
    for node in nodes:
        node_id = node.replace(" ", "_")
        mermaid_code += f"    {node_id}[{node}]\n"
    
    # Add END node if it appears in edges
    if any("END" in str(e) for e in direct_edges + conditional_edges):
        mermaid_code += "    END((END))\n"
    
    # Add direct edges
    for edge in direct_edges:
        source = edge["source"]
        target = edge["target"]
        mermaid_code += f"    {source} --> {target}\n"
    
    # Add conditional edges
    for edge in conditional_edges:
        source = edge["source"]
        target = edge["target"]
        condition = edge["condition"]
        mermaid_code += f"    {source} -->|{condition}| {target}\n"
    
    # Create HTML file with embedded Mermaid diagram
    html_content = f"""<!DOCTYPE html>
<html>
<head>
    <title>LangGraph Workflow Visualization</title>
    <script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #333;
            border-bottom: 1px solid #eee;
            padding-bottom: 10px;
        }}
        .mermaid {{
            margin: 20px 0;
            overflow: auto;
        }}
        .workflow-info {{
            margin-top: 20px;
            padding: 15px;
            background-color: #f9f9f9;
            border-radius: 4px;
            font-size: 14px;
        }}
        .node-list {{
            margin-top: 10px;
            column-count: 2;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>LangGraph Workflow Visualization</h1>
        
        <div class="mermaid">
{mermaid_code}
        </div>
        
        <div class="workflow-info">
            <strong>Workflow Summary:</strong>
            <p>Entry Point: router</p>
            <p>Total Nodes: {len(nodes)}</p>
            <p>Direct Connections: {len(direct_edges)}</p>
            <p>Conditional Branches: {len(conditional_edges)}</p>
            
            <strong>Workflow Nodes:</strong>
            <div class="node-list">
                <ul>
                    {"".join(f"<li>{node}</li>" for node in nodes)}
                </ul>
            </div>
        </div>
    </div>

    <script>
        mermaid.initialize({{ startOnLoad: true, theme: 'default', securityLevel: 'loose', flowchart: {{ htmlLabels: true }} }});
    </script>
</body>
</html>"""

    # Write HTML to file
    html_file = "workflow_diagram.html"
    with open(html_file, "w") as f:
        f.write(html_content)
    
    # Also save raw Mermaid code
    with open("workflow_diagram.mmd", "w") as f:
        f.write(mermaid_code)
    
    print(f"✓ Workflow diagram generated as HTML: {os.path.abspath(html_file)}")
    print(f"✓ Raw Mermaid code saved to: {os.path.abspath('workflow_diagram.mmd')}")
    
    # Try to open the HTML file with the default browser
    try:
        print("✓ Opening diagram in default browser...")
        os.system(f"start {html_file}")
    except:
        print(f"→ To view the diagram, open {html_file} in your web browser")
    
    return os.path.abspath(html_file)

# Export workflow as JSON for reference
def export_workflow_json():
    """Export workflow structure as JSON for reference"""
    try:
        # Get nodes and entry point
        try:
            nodes = list(app.graph.nodes.keys())
            entry_point = app.graph.entry_point
        except Exception:
            # Fallback for older versions or different structures
            nodes = [
                "router", "fitness_info", "fill_user_info", "fitness_predict", 
                "fitness_answer", "skin_classify", "analyzer", "tavily_agent",
                "skin_answer", "optimizer", "search", "rag_query", "context_formatter",
                "rag_answer"
            ]
            entry_point = "router"
            
        # Create workflow data structure
        workflow_data = {
            "nodes": nodes,
            "entry_point": entry_point,
            "edges": {},
            "conditional_edges": {}
        }
        
        # Try to extract direct edges from graph
        try:
            if hasattr(app.graph, "edges"):
                for source, target in app.graph.edges.items():
                    if source not in workflow_data["edges"]:
                        workflow_data["edges"][source] = []
                    workflow_data["edges"][source].append(str(target))
        except Exception:
            # Fallback edges from workflow definition
            direct_edges = {
                "fill_user_info": ["fitness_predict"],
                "fitness_predict": ["fitness_answer"],
                "fitness_answer": ["END"],
                "skin_classify": ["analyzer"],
                "tavily_agent": ["skin_answer"],
                "skin_answer": ["END"],
                "optimizer": ["search", "rag_query"],
                "search": ["context_formatter"],
                "rag_query": ["context_formatter"],
                "context_formatter": ["rag_answer"],
                "rag_answer": ["END"]
            }
            workflow_data["edges"] = direct_edges
        
        # Try to extract conditional edges from graph
        try:
            if hasattr(app.graph, "conditional_edges"):
                for source, targets in app.graph.conditional_edges.items():
                    workflow_data["conditional_edges"][source] = {
                        condition: str(target) for condition, target in targets.items()
                    }
        except Exception:
            # Fallback conditional edges from workflow definition
            conditional_edges = {
                "router": {
                    "fitness": "fitness_info",
                    "skin": "skin_classify",
                    "rag": "optimizer"
                },
                "fitness_info": {
                    "fill_user_info": "fill_user_info",
                    "fitness_predict": "fitness_predict"
                },
                "analyzer": {
                    "tavily_agent": "tavily_agent",
                    "END": "END"
                }
            }
            workflow_data["conditional_edges"] = conditional_edges
        
        # Write to JSON file
        json_file = "workflow_data.json"
        with open(json_file, "w") as f:
            json.dump(workflow_data, f, indent=2)
        
        print(f"✓ Workflow data exported to: {os.path.abspath(json_file)}")
        return os.path.abspath(json_file)
    except Exception as e:
        print(f"❌ Error exporting workflow data: {str(e)}")
        return None

if __name__ == "__main__":
    print("🔄 Simple LangGraph Workflow Visualizer")
    print("=" * 50)
    
    # Generate visualization
    diagram_path = generate_workflow_diagram()
    
    # Export workflow data
    json_path = export_workflow_json()
    
    print("=" * 50)
    print("🎉 Process complete!")
    print(f"📊 HTML Diagram: {diagram_path}")
    if json_path:
        print(f"📋 JSON Data: {json_path}")
    print("\nThis visualization is created using Mermaid.js embedded in HTML.")
    print("It can be viewed in any modern web browser without additional dependencies.")