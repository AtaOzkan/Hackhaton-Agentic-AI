from state_clean import AgentState
from model import BasetenLLM
from langgraph.graph import END
import joblib
import pandas as pd
from langchain.schema import HumanMessage
import json
from typing import Dict, Any, List
from fitness_class import FitnessPredictor
from tavily_client_api import tavily
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent


def limit_response_length(response: str, max_words: int = 300, max_chars: int = 2500) -> str:
    """
    Limits the length of LLM response to make answers more concise but complete.
    
    Args:
        response: The LLM response text to limit
        max_words: Maximum number of words in the response
        max_chars: Maximum number of characters in the response
    
    Returns:
        The shortened response
    """
    # Log original response stats
    orig_word_count = len(response.split())
    orig_char_count = len(response)
    
    print(f"📊 Original response: {orig_word_count} words, {orig_char_count} characters")
    
    # If response is already short enough, return it as is
    if orig_word_count <= max_words and orig_char_count <= max_chars:
        print("✅ Response already within limits, no truncation needed")
        return response
    
    # First try sentence-based truncation (keep complete sentences)
    sentences = []
    current_sentence = ""
    word_count = 0
    char_count = 0
    
    for char in response:
        current_sentence += char
        char_count += 1
        
        if char in ['.', '!', '?'] and len(current_sentence) > 1:
            sentences.append(current_sentence)
            word_count += len(current_sentence.split())
            
            # Check if we've reached our limits after this sentence
            if word_count >= max_words or char_count >= max_chars:
                break
                
            current_sentence = ""
    
    # Include any partial sentence if we have one
    if current_sentence and word_count < max_words and char_count < max_chars:
        sentences.append(current_sentence)
    
    # If sentence-based approach didn't work, fall back to word-based
    if not sentences:
        words = response.split()
        shortened = " ".join(words[:max_words])
        
        # If still too long, do character-based truncation
        if len(shortened) > max_chars:
            shortened = response[:max_chars]
            
            # Try to find the last complete sentence
            last_period = shortened.rfind(".")
            if last_period > len(shortened) * 0.7:  # Only if period is far enough in the text
                shortened = shortened[:last_period+1]
        
        final_response = shortened
    else:
        # Join complete sentences
        final_response = "".join(sentences)
    
    # Log shortened response stats
    new_word_count = len(final_response.split())
    new_char_count = len(final_response)
    
    print(f"✂️ Truncated response: {new_word_count} words, {new_char_count} characters")
    print(f"📉 Reduction: {orig_word_count - new_word_count} words ({(1 - new_word_count/orig_word_count)*100:.1f}%)")
    
    return final_response


def fitness_answer_node(state: AgentState):
    """Generate personalized fitness answer using LLM and ensure the workflow stops."""
    print("📝 Entering fitness_answer_node")
    
    # Initialize LLM
    llm = BasetenLLM()
    
    # Get prediction or set default
    pred = state.get("prediction")
    if pred is None:
        print("⚠️ No prediction available. Using default.")
        pred = 1  # Default to being fit
    
    # Get user info for personalized response
    user_info = state.get("user_info", {})
    
    # Create a prompt template for the LLM
    template = """
You are a professional fitness coach providing concise, personalized fitness guidance.

USER PROFILE:
- Age: {age} years
- Gender: {gender_text}
- Height: {height} cm
- Weight: {weight} kg
- BMI: {bmi:.1f}
- Resting Heart Rate: {heart_rate} bpm
- Blood Pressure: {blood_pressure}
- Sleep: {sleep} hours per night
- Nutrition Quality: {nutrition}/10
- Activity Level: {activity}/5
- Smoking Status: {smoking}

PREDICTION:
Our fitness model has determined that this person is {prediction_text}.

TASK:
Provide a brief, personalized fitness assessment and key recommendations. Keep it concise:
1. A short evaluation of their current fitness status (1-2 sentences)
2. 3-5 specific, actionable recommendations prioritized for their profile
3. If they smoke, include brief advice on quitting
4. End with a short encouraging message

Keep your entire response under 200 words. Be direct and focused on the most important advice.
Use bullet points for recommendations. Focus on practical, immediately actionable steps.
"""
    
    # Convert numeric values to text descriptions for better LLM understanding
    gender_text = "Male" if user_info.get("gender", 1) == 1 else "Female"
    smoking_text = "Smoker" if user_info.get("smokes", 0) == 1 else "Non-smoker"
    prediction_text = "Fit" if pred == 1 else "Not Optimally Fit"
    
    # Calculate BMI for the prompt
    try:
        height_m = user_info.get("height_cm", 170) / 100
        bmi = user_info.get("weight_kg", 70) / (height_m * height_m)
    except:
        bmi = 22.0  # Default BMI if calculation fails
    
    # Format the blood pressure
    blood_pressure = user_info.get("blood_pressure", "120/80")
    if isinstance(blood_pressure, (int, float)):
        blood_pressure = f"{blood_pressure}/80"
    
    # Fill the template with user info
    # Ensure activity_index is treated as a value between 0-5
    activity_level = user_info.get("activity_index", 2)
    # Ensure activity level is in the correct range (0-5)
    if activity_level > 5:
        activity_level = min(5, activity_level / 2)  # Scale down if it was on 0-10 scale
        
    prompt = template.format(
        age=user_info.get("age", 30),
        gender_text=gender_text,
        height=user_info.get("height_cm", 170),
        weight=user_info.get("weight_kg", 70),
        bmi=bmi,
        heart_rate=user_info.get("heart_rate", 70),
        blood_pressure=blood_pressure,
        sleep=user_info.get("sleep_hours", 7),
        nutrition=user_info.get("nutrition_quality", 5),
        activity=activity_level,
        smoking=smoking_text,
        prediction_text=prediction_text
    )
    
    try:
        # Generate response using LLM
        print("🧠 Generating personalized fitness assessment with LLM...")
        raw_response = llm.invoke(prompt)
        
        # Apply length limitation while ensuring complete sentences
        response = limit_response_length(raw_response, max_words=300, max_chars=2000)
        
        # Set the answer based on limited LLM response
        state["answer"] = response
    except Exception as e:
        print(f"⚠️ LLM generation failed: {str(e)}")
        
        # Fallback to basic responses if LLM fails
        fallback_answers = {
            0: "Based on your information, there are areas where you could improve your fitness. Consider increasing your physical activity, improving your nutrition quality, and ensuring you get adequate sleep. Regular cardiovascular exercise, strength training, and a balanced diet would be beneficial for improving your overall fitness level.",
            1: "Based on your information, you appear to be in good fitness condition! Your data suggests that you maintain a healthy lifestyle with appropriate physical activity and good nutrition habits. To maintain or further improve your fitness level, continue with your current routine and consider adding variety to your workouts to challenge different muscle groups."
        }
        state["answer"] = fallback_answers.get(pred, "Thank you for providing your fitness information. Based on the data, we recommend maintaining a balanced diet, regular exercise, and good sleep habits for optimal health.")
    
    # Ensure we mark the state as done to stop the workflow
    state["done"] = True
    
    print(f"✅ Fitness assessment generated for prediction: {prediction_text}")
    print("✅ Workflow complete!")
    
    return state

def query_first_aid_database(query_text, n_results=3):
    """Query the first aid database with the given text."""
    try:
        import chromadb
        
        # Create a client connected to the database
        client = chromadb.PersistentClient(path="./hackhaton_db")
        
        # Get the collection
        collection = client.get_collection(name="first_aid_docs")
        
        # Query the collection
        results = collection.query(
            query_texts=[query_text],
            n_results=n_results
        )
        
        # Format the results into a context string
        context = ""
        
        # Print detailed information about retrieved chunks in the terminal
        print("\n" + "=" * 50)
        print("🔍 Retrieved Database Chunks:")
        print("=" * 50)
        
        for i, (document, metadata, distance) in enumerate(zip(
                results['documents'][0],
                results['metadatas'][0],
                results['distances'][0])):
            relevance = 1 - distance  # Convert distance to relevance score
            source = metadata.get('source', 'Unknown')
            page = metadata.get('page', 'Unknown')
            
            # Print chunk details to terminal
            print(f"\n📄 CHUNK {i+1}")
            print(f"📊 Relevance: {relevance:.2f}")
            print(f"📚 Source: {source}")
            print(f"📝 Page: {page}")
            print(f"📋 Content:\n{document}")
            print("-" * 40)
            
            # Add to context for the LLM
            context += f"Document {i+1} (Relevance: {relevance:.2f}, Source: {source}, Page: {page}):\n{document}\n\n"
        
        print("=" * 50)
        return context
    except Exception as e:
        print(f"Error querying database: {e}")
        return f"Error querying database: {e}"

def rag_query_node(state: AgentState):
    """Query the first aid database with the user's question.
    Designed to run in parallel with other nodes.
    """
    print("📝 Entering rag_query_node")
    
    # Get the user's query - try optimized query first, then fall back to other options
    # This ensures it works well in parallel execution
    query = state.get("optimized_query") or state.get("query", "") or state.get("parallel_query", "")
    
    # Inform the user that we're searching the database
    print(f"🔎 Searching first aid database for information related to: \"{query}\"")
    
    # Query the database to get relevant context
    context = query_first_aid_database(query)
    
    print(f"✅ Database query completed - retrieved {context.count('Document') if context else 0} chunks")
    
    # For parallel execution, return a new state with only our changes
    # instead of modifying the existing state
    return {"research_context": context}


# ---------------------- #
# Router agent
# ---------------------- #
def llm_router_agent(state: AgentState):
    llm = BasetenLLM()
    template = """
You are a router agent.  
Classify the user input into one of: fitness / skin / rag / none.  

User query: "{query}"  
Image provided: {has_image}  

Classification rules:
- fitness → Queries about exercise, workouts, fitness level, health/biological age estimation, or personal fitness evaluation.  
- skin → Queries about skin conditions, dermatology, skin disease detection, or skin-related images.  
- rag → Queries about first aid, drug interactions, anesthesia, perioperative care, or general medical question-answering based on external knowledge.  
- none → Queries that do not fit into the above categories.  

Answer with only one word: fitness / skin / rag / none

"""
    resp = llm.invoke(template.format(
        query=state["query"],
        has_image="yes" if state.get("image_path") else "no"
    ))
    resp = resp.strip().lower()
    
    # Store the route in state
    if resp not in ["fitness", "skin", "rag"]:
        state["route"] = END
    else:
        state["route"] = resp
        print(f"Query routed to: {resp}")

    return state 

# ---------------------- #
# Fitness info collector
# ---------------------- #
REQUIRED_FIELDS = [
    "age",
    "height_cm",
    "weight_kg",
    "heart_rate",
    "blood_pressure",
    "sleep_hours",
    "nutrition_quality",
    "activity_index",
    "smokes",
    "gender"
]

def extract_fitness_info_with_llm(query: str, llm) -> Dict[str, Any]:
    """
    Use LLM to extract fitness information from user query.
    Returns a dictionary with extracted values.
    """
    
    extraction_prompt = f"""
    Extract fitness and health information from the following user query. 
    
    Required fields to look for:
    - age: age in years (integer)
    - height_cm: height in centimeters (integer) - convert from feet/inches if needed
    - weight_kg: weight in kilograms (integer) - convert from pounds if needed  
    - heart_rate: resting heart rate in beats per minute (integer)
    - blood_pressure: blood pressure as "systolic/diastolic" (string like "120/80")
    - sleep_hours: average sleep hours per night (float)
    - nutrition_quality: nutrition quality on scale 1-10 (integer)
    - activity_index: physical activity level on scale 1-10 (integer)
    - smokes: smoking status - "yes" or "no" (string)
    - gender: "male" or "female" (string)

    User query: "{query}"
    
    Instructions:
    1. Only extract information that is clearly stated or strongly implied in the query
    2. Do not guess or make assumptions about missing information
    3. Convert units as needed (feet/inches to cm, pounds to kg)
    4. For scales (nutrition_quality, activity_index), only extract if user gives a number or clear indication
    5. For smoking, only extract if clearly mentioned
    
    Return ONLY a valid JSON object with the extracted fields. If no relevant information is found, return {{}}.
    
    Examples:
    - "I'm 25, weigh 70kg, 175cm tall" → {{"age": 25, "weight_kg": 70, "height_cm": 175}}
    - "30 year old male, very active" → {{"age": 30, "gender": "male"}}
    - "My BP is 120/80, I sleep 8 hours" → {{"blood_pressure": "120/80", "sleep_hours": 8.0}}
    
    JSON response:
    """
    
    try:
        # Pass the prompt directly as a string, not as a list of messages
        response_text = llm.invoke(extraction_prompt)
        
        # Try to parse JSON from response
        # Look for JSON object in the response
        start_idx = response_text.find('{')
        end_idx = response_text.rfind('}') + 1
        
        if start_idx != -1 and end_idx != 0:
            json_str = response_text[start_idx:end_idx]
            extracted_info = json.loads(json_str)
            
            # Validate extracted information
            validated_info = validate_extracted_info(extracted_info)
            return validated_info
        else:
            print(f"No JSON found in LLM response: {response_text}")
            return {}
            
    except json.JSONDecodeError as e:
        print(f"JSON parsing error: {e}")
        print(f"LLM response: {response_text}")
        return {}
    except Exception as e:
        print(f"LLM extraction error: {e}")
        return {}

def validate_extracted_info(info: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate and clean extracted information to ensure it meets expected formats and ranges.
    """
    validated = {}
    
    # Age validation
    if 'age' in info:
        try:
            age = int(info['age'])
            if 10 <= age <= 120:
                validated['age'] = age
        except (ValueError, TypeError):
            pass
    
    # Height validation
    if 'height_cm' in info:
        try:
            height = int(info['height_cm'])
            if 100 <= height <= 250:
                validated['height_cm'] = height
        except (ValueError, TypeError):
            pass
    
    # Weight validation
    if 'weight_kg' in info:
        try:
            weight = int(info['weight_kg'])
            if 30 <= weight <= 300:
                validated['weight_kg'] = weight
        except (ValueError, TypeError):
            pass
    
    # Heart rate validation
    if 'heart_rate' in info:
        try:
            hr = int(info['heart_rate'])
            if 40 <= hr <= 200:
                validated['heart_rate'] = hr
        except (ValueError, TypeError):
            pass
    
    # Blood pressure validation
    if 'blood_pressure' in info:
        bp = str(info['blood_pressure'])
        if '/' in bp:
            try:
                parts = bp.split('/')
                if len(parts) == 2:
                    systolic = int(parts[0])
                    diastolic = int(parts[1])
                    if 80 <= systolic <= 200 and 50 <= diastolic <= 120:
                        validated['blood_pressure'] = bp
            except (ValueError, TypeError):
                pass
    
    # Sleep hours validation
    if 'sleep_hours' in info:
        try:
            sleep = float(info['sleep_hours'])
            if 2 <= sleep <= 12:
                validated['sleep_hours'] = sleep
        except (ValueError, TypeError):
            pass
    
    # Nutrition quality validation
    if 'nutrition_quality' in info:
        try:
            nutrition = int(info['nutrition_quality'])
            if 1 <= nutrition <= 10:
                validated['nutrition_quality'] = nutrition
        except (ValueError, TypeError):
            pass
    
    # Activity index validation
    if 'activity_index' in info:
        try:
            activity = int(info['activity_index'])
            if 1 <= activity <= 10:
                validated['activity_index'] = activity
        except (ValueError, TypeError):
            pass
    
    # Smoking status validation
    if 'smokes' in info:
        smoke_status = str(info['smokes']).lower()
        if smoke_status in ['yes', 'no', '1', '0', 'true', 'false']:
            # Convert to numeric: 1 for yes, 0 for no
            validated['smokes'] = 1 if smoke_status in ['yes', '1', 'true'] else 0
    
    # Gender validation
    if 'gender' in info:
        gender = str(info['gender']).lower()
        if gender in ['male', 'female', 'm', 'f', 'man', 'woman', 'boy', 'girl', '1', '0']:
            # Convert to numeric: 1 for male, 0 for female
            validated['gender'] = 1 if gender in ['male', 'm', 'man', 'boy', '1'] else 0
    
    return validated

def generate_missing_fields_prompt(missing_fields: List[str], current_info: Dict[str, Any], llm) -> str:
    """Generate a user-friendly prompt for missing fields using LLM."""
    
    field_descriptions = {
        "age": "your age (in years)",
        "height_cm": "your height (in cm or feet/inches)", 
        "weight_kg": "your weight (in kg or lbs)",
        "heart_rate": "your resting heart rate (in bpm)",
        "blood_pressure": "your blood pressure (format: systolic/diastolic, e.g., 120/80)",
        "sleep_hours": "your average sleep hours per night",
        "nutrition_quality": "your nutrition quality on a scale of 1-10 (1=very poor, 10=excellent)",
        "activity_index": "your activity level on a scale of 1-10 (1=sedentary, 10=very active)",
        "smokes": "whether you smoke (yes/no)",
        "gender": "your gender (male/female)"
    }
    
    prompt = f"""
    I need to collect some additional health and fitness information to provide you with accurate results.
    
    Information I still need:
    {chr(10).join([f"- {field_descriptions.get(field, field)}" for field in missing_fields])}
    
    {"Information I already have: " + ", ".join(current_info.keys()) if current_info else ""}
    
    Generate a friendly, conversational message asking the user for the missing information. 
    Make it sound natural and helpful, not like a form. Be specific about formats where needed 
    (e.g., blood pressure as "120/80", scales as numbers 1-10).
    
    Keep the response concise but encouraging.
    """
    
    try:
        # Pass the prompt directly as a string
        response = llm.invoke(prompt)
        return response
    except Exception as e:
        # Fallback message if LLM fails
        missing_list = [field_descriptions.get(field, field) for field in missing_fields]
        return f"I need a bit more information: {', '.join(missing_list)}. Please provide these details so I can help you better!"

def fitness_info_collector_node(state: AgentState):
    """
    Collects required fitness information from user query using LLM extraction.
    Continues to ask for missing fields until all are provided.
    """
    llm = BasetenLLM()  # Initialize LLM
    query = state.get("query", "")
    current_user_info = state.get("user_info", {})
    
    # Extract new information from the current query using LLM
    extracted_info = extract_fitness_info_with_llm(query, llm)
    
    # Merge with existing user info
    if current_user_info:
        current_user_info.update(extracted_info)
    else:
        current_user_info = extracted_info
    
    # Check which fields are still missing
    missing_fields = [field for field in REQUIRED_FIELDS if field not in current_user_info or current_user_info[field] is None]
    
    if missing_fields:
        # Generate natural prompt for missing fields using LLM
        answer = generate_missing_fields_prompt(missing_fields, current_user_info, llm)
        
        return {
            **state,
            "user_info": current_user_info,
            "answer": answer,
            "done": False  # Make sure we're not done yet
        }
    
    # All fields are present - proceed to next step
    print(f"All fields collected: {current_user_info}")
    return {
        **state,
        "user_info": current_user_info,
        "answer": None,  # Clear answer since we have all info
        "done": False    # Still not done until prediction is made
    }

def fill_user_info_node(state: AgentState):
    """
    Interactive node to collect all required fitness information from the user via terminal.
    This node will ensure all required fields are collected before proceeding.
    """
    user_info = state.get("user_info", {})
    missing = [f for f in REQUIRED_FIELDS if f not in user_info or user_info[f] is None]
    
    # Friendly field names for better prompts
    field_names = {
        "age": "your age (years)",
        "height_cm": "your height (cm)",
        "weight_kg": "your weight (kg)",
        "heart_rate": "your resting heart rate (bpm)",
        "blood_pressure": "your blood pressure (e.g., 120/80)",
        "sleep_hours": "your average sleep hours per night",
        "nutrition_quality": "your nutrition quality (1-10)",
        "activity_index": "your activity level (0-5)",
        "smokes": "whether you smoke (yes/no)",
        "gender": "your gender (male/female)"
    }
    
    print("\nPlease enter the following information:")
    
    # Loop through each missing field and collect it
    for field in missing:
        prompt = field_names.get(field, field)
        val = input(f"Enter {prompt}: ")
        
        # Type conversion
        try:
            if field == "age":
                val = int(val)
            elif field == "heart_rate":
                val = int(val)
            elif field == "blood_pressure":
                # Keep as string but validate format
                if '/' not in val:
                    val = f"{val}/80"  # Default diastolic if only systolic given
            elif field in ["height_cm", "weight_kg", "sleep_hours"]:
                val = float(val)
            elif field == "nutrition_quality":
                # Scale from 0-10
                val = int(float(val))
                if val < 0:
                    val = 0
                elif val > 10:
                    val = 10
            elif field == "activity_index":
                # Scale from 0-5
                val = int(float(val))
                if val < 0:
                    val = 0
                elif val > 5:
                    val = 5
            elif field == "smokes":
                # 0 means no, 1 means yes
                val = 1 if val.lower() in ['yes', 'y', '1', 'true', 'smoke', 'smoker'] else 0
            elif field == "gender":
                # 0 is female, 1 is male
                val = 1 if val.lower() in ['male', 'm', 'boy', 'man', '1'] else 0
        except ValueError:
            print(f"Invalid value for {field}: {val}. Using default.")
            # Set default values for invalid inputs
            if field == "age":
                val = 30
            elif field == "heart_rate":
                val = 70
            elif field == "blood_pressure":
                val = "120/80"
            elif field == "height_cm":
                val = 170.0
            elif field == "weight_kg":
                val = 70.0
            elif field == "sleep_hours":
                val = 7.0
            elif field == "nutrition_quality":
                val = 5
            elif field == "activity_index":
                val = 2  # Default to middle of 0-5 range
            elif field == "smokes":
                val = 0
            elif field == "gender":
                val = 1
        
        user_info[field] = val
        print(f"✓ Set {field} to {val}")
    
    # Return updated state with all user info
    print("✅ All fitness information collected!")
    return {
        **state,
        "user_info": user_info,
        "answer": None  # Reset answer as we now have all data to proceed
    }


def fitness_predictor_node(state: AgentState):
    """
    Predict fitness level using the pretrained model.
    Uses user information from state to make prediction.
    """
    try:
        # Get user information from state
        user_info = state.get("user_info", {})
        
        if not user_info:
            print("❌ No user information found for fitness prediction")
            state["prediction"] = None
            return state
        
        # Create DataFrame from user info (use actual user data)
        new_user = pd.DataFrame([{
            "age": user_info["age"],
            "height_cm": user_info["height_cm"],
            "weight_kg": user_info["weight_kg"],
            "heart_rate": user_info["heart_rate"],
            "blood_pressure": user_info["blood_pressure"],
            "sleep_hours": user_info["sleep_hours"],
            "nutrition_quality": user_info["nutrition_quality"],
            "activity_index": user_info["activity_index"],
            "smokes": user_info["smokes"],
            "gender": user_info["gender"]
        }])
        
        # Handle blood pressure - extract systolic value if it's a string
        if isinstance(new_user.loc[0, "blood_pressure"], str):
            bp_str = new_user.loc[0, "blood_pressure"]
            if "/" in bp_str:
                systolic = int(bp_str.split("/")[0])
            else:
                systolic = int(bp_str)
            new_user.loc[0, "blood_pressure"] = systolic
        
        # Use the exact same approach as your test.py script
        # Import FitnessPredictor
        from fitness_class import FitnessPredictor
        
        # Load the model using FitnessPredictor.load exactly as in test.py
        loaded_predictor = FitnessPredictor.load("./resources/fitness_model.pkl")
        
        # Make prediction
        prediction = loaded_predictor.predict(new_user)
        
        # Store prediction in state
        state["prediction"] = int(prediction[0])  # Convert numpy int to Python int
        
        print(f"✅ Fitness prediction: {'Fit' if prediction[0] == 1 else 'Not Fit'}")
        
    except Exception as e:
        print(f"❌ Error in fitness prediction: {str(e)}")
        state["prediction"] = None
    
    return state

#RAG nodes
    
def optimize_query_node(state: AgentState):
    """Optimize user query for better retrieval (specific for first aid).
    This function now prepares a query for parallel execution.
    """
    print("🔍 Entering optimize_query_node")
    llm = BasetenLLM()

    query = state.get("query", "")
    if not query:
        print("⚠️ No query found in state.")
        # Return only what we're changing
        return {
            "optimized_query": "",
            "parallel_query": query
        }

    template = """You are a query optimization assistant.
Your task is to rewrite the following user question into a clearer and more concise form 
that is better suited for retrieving information from a medical first aid knowledge base.
Keep your optimized query SHORT (maximum 50 words) and focused on the core information need.
Do NOT include explanations, alternatives, or commentary - ONLY provide the optimized query itself.

Original Question:
{query}

Optimized Query:"""

    optimized = llm.invoke(template.format(query=query)).strip()
    print(f"✅ Optimized query: {optimized}")
    
    # Return only what we're changing to avoid parallel execution issues
    return {
        "optimized_query": optimized,
        "parallel_query": query
    }

def tavily_search_agent(state: AgentState):
    """Perform web research using Tavily search.
    Designed to run in parallel with other nodes.
    """
    print("🌐 Entering tavily_search_agent")

    # Use original query for better reliability with external APIs
    # Optimized queries might be too long or have formatting issues
    query = state.get("parallel_query", "") or state.get("query", "")
    
    # Limit query to 300 characters to avoid Tavily API errors
    if len(query) > 300:
        query = query[:300]
    
    if not query:
        print("⚠️ No query to search.")
        # For parallel execution, return a new state with only our changes
        return {"tavily_context": ""}

    try:
        print(f"🔎 Searching Tavily for: \"{query}\"")
        response = tavily.search(query=query, max_results=1)
        all_info = []
        for r in response.get('results', []):
            all_info.append(r.get('content', ''))
        tavily_context = "\n".join(all_info)
        print(f"✅ Tavily search results retrieved")
    except Exception as e:
        print(f"❌ Tavily search failed: {e}")
        tavily_context = ""

    # For parallel execution, return a new state with only our changes
    return {"tavily_context": tavily_context}

def context_formatter_node(state: AgentState):
    """Format and unify RAG + Tavily search contexts before sending to final LLM.
    This node receives results from parallel executions and combines them.
    """
    print("🧩 Entering context_formatter_node")

    # Access contexts from both parallel branches
    rag_context = state.get("research_context", "")
    tavily_context = state.get("tavily_context", "")
    
    # Recover the original query if needed
    query = state.get("query", "") or state.get("parallel_query", "")

    if not rag_context and not tavily_context:
        print("⚠️ No context found to format.")
        # Return only what we're changing to avoid parallel execution issues
        return {"final_context": ""}

    template = """You are a medical assistant preparing context for a first aid assistant.
You are given two types of context:
1. Knowledge base context from first aid documents (RAG).
2. Web research context from internet search.

Your task:
- Merge the information.
- Remove redundancies.
- Highlight the most relevant facts for answering the user's question.
- Preserve step-by-step instructions if any exist.
- Keep the context concise and medically accurate.

Original Question:
{query}

RAG Context:
{rag}

Web Research Context:
{web}

Final Unified Context:"""

    try:
        llm = BasetenLLM()
        final_context = llm.invoke(template.format(
            query=query,
            rag=rag_context,
            web=tavily_context
        )).strip()
        print("✅ Final context prepared for answer node.")
    except Exception as e:
        print(f"⚠️ Error formatting context: {str(e)}")
        # If LLM fails, just concatenate the contexts with some basic formatting
        final_context = f"Query: {query}\n\n"
        
        if rag_context:
            final_context += f"Database Information:\n{rag_context}\n\n"
            
        if tavily_context:
            final_context += f"Web Information:\n{tavily_context}"
    
    # Return only what we're changing to avoid parallel execution issues
    return {"final_context": final_context}

def rag_answer_node(state: AgentState):
    """Generate answers for first aid questions using formatted final context."""
    print("📝 Entering rag_answer_node")
    
    final_context = state.get("final_context", "")
    if not final_context:
        print("⚠️ No final context available. Using fallback message.")
        fallback_answer = (
            "I'm sorry, but I couldn't find any relevant information to answer your question. "
            "Please try rephrasing your question or ask about a different first aid topic."
        )
        return {"answer": fallback_answer, "done": True}
    
    template = """You are a medical assistant specialized in first aid.

Context:
{context}

User Question:
{query}

Based on the context provided, provide a concise and direct answer to the question.
Keep your response brief but accurate, using bullet points for instructions.
Use maximum 3-4 short paragraphs total and focus on the most important information.
Prioritize actionable steps over background information.

Answer:"""
    
    try:
        llm = BasetenLLM()
        # Generate the answer
        raw_answer = llm.invoke(template.format(
            context=final_context,
            query=state.get("query", "")
        ))
        # Apply length limitation while ensuring complete sentences
        answer = limit_response_length(raw_answer, max_words=300, max_chars=2000)
        print(f"✅ First aid answer generated for query: {state.get('query', '')}")
    except Exception as e:
        print(f"⚠️ Error generating answer: {str(e)}")
        # Extract relevant information from context to create a fallback answer
        answer = "Based on first aid information for burns:\n\n"
        
        # Add some key points from the context
        if "first degree" in final_context.lower():
            answer += "- For first-degree burns (reddened skin): Cool with cold water and apply sterile dressing.\n"
        if "second degree" in final_context.lower():
            answer += "- For second-degree burns (blistered skin): Cool with water, clean carefully, and cover with sterile gauze.\n"
        if "third degree" in final_context.lower():
            answer += "- For third-degree burns (charred skin): Seek immediate medical attention. Cover with sterile dressing.\n"
            
        answer += "\nGeneral burn treatment steps:\n"
        answer += "1. Cool the burn with cool (not cold) water for 10-15 minutes\n"
        answer += "2. Remove jewelry and tight items from the area\n"
        answer += "3. Cover with sterile, non-stick bandage or clean cloth\n"
        answer += "4. Take pain relievers if needed\n"
        answer += "5. Seek medical attention for serious burns\n"
    
    # Return only what we're changing
    return {"answer": answer, "done": True}


# -------------------------------
# skin_answer_node
# -------------------------------

def analyzer(state: AgentState):
    confidence_threshold = 0.50
    if state["confidence"] >= confidence_threshold:
        # High confidence: continue to tavily_agent
        state["detected_issue"] = state["classification"]
        state["route_to_end"] = False
        print(f"✅ High confidence ({state['confidence']:.2f}): Routing to tavily_agent")
        return state
    else:
        # Low confidence: go directly to END
        state["answer"] = "I looked but there is no skin issue."
        state["route_to_end"] = True
        print(f"❌ Low confidence ({state['confidence']:.2f}): Routing directly to END")
        return state


def tavily_agent_node(state: AgentState):
    # Assume this agent searches or fetches info about the detected skin issue
    issue = state.get("detected_issue")
    if issue:
        state["tavily_result"] = f"Relevant info about {issue}"  # Replace with actual search
    return state

def skin_answer_node(state: AgentState): 
    llm = BasetenLLM()
    template = """You are a dermatologist assistant. 
    
Image classification result: {cls} with confidence {conf:.2f}. 
User question: {query} 
Additional info: {info}

Generate a concise, direct answer about the skin condition. Keep your response brief (maximum 150 words).
Focus on these key points:
1. What the condition is
2. Basic care recommendations
3. When to see a doctor

Use bullet points where appropriate. Prioritize practical advice over lengthy explanations."""

    raw_answer = llm.invoke(template.format(
        cls=state["classification"],
        conf=state["confidence"],
        query=state["query"],
        info=state.get("tavily_result", "No additional info available.")
    ))
    
    # Apply length limitation while ensuring complete sentences
    state["answer"] = limit_response_length(raw_answer, max_words=250, max_chars=1800)
    return state