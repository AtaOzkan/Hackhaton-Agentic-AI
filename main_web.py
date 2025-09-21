from flask import Flask, request, jsonify, render_template, send_from_directory, session, redirect, url_for, flash
from werkzeug.utils import secure_filename
from flask_bcrypt import Bcrypt
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from pymongo import MongoClient
from bson.objectid import ObjectId
import os
import tempfile
import sys
import time
import uuid
import datetime
import re
from workflow_clean import app, graph
from state_clean import AgentState
from fitness_class import FitnessPredictor
from node_clean import REQUIRED_FIELDS, fitness_info_collector_node, fitness_predictor_node, fitness_answer_node
import importlib
import copy

# Initialize Flask app
flask_app = Flask(__name__)
flask_app.config['UPLOAD_FOLDER'] = tempfile.gettempdir()
flask_app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload size
flask_app.config['SECRET_KEY'] = os.urandom(24)

# Error handling for better debugging
@flask_app.errorhandler(Exception)
def handle_exception(e):
    import traceback
    # Print the error and traceback for debugging
    print(f"Unhandled Exception: {str(e)}")
    print(traceback.format_exc())
    
    # Return JSON response for API endpoints
    if request.path.startswith('/query') or request.path.startswith('/fitness_followup'):
        return jsonify({
            'type': 'final_answer',
            'answer': 'An error occurred while processing your request. Please try again.',
            'error': str(e) if flask_app.debug else 'Internal server error'
        }), 500
    
    # For regular routes, show an error page
    return "An error occurred while processing your request. Please try again.", 500

# MongoDB Atlas connection
# Replace with your MongoDB Atlas connection string
mongo_uri = "API_KEY"
try:
    mongo_client = MongoClient(mongo_uri)
    db = mongo_client.healthcareassistant
    print("Connected to MongoDB Atlas")
    
    # Create indexes if they don't exist
    if "users" in db.list_collection_names():
        db.users.create_index("username", unique=True)
    if "chats" in db.list_collection_names():
        db.chats.create_index([("user_id", 1), ("created_at", -1)])
    if "messages" in db.list_collection_names():
        db.messages.create_index([("chat_id", 1), ("timestamp", 1)])
        
except Exception as e:
    print(f"Failed to connect to MongoDB Atlas: {str(e)}")
    # Fallback to in-memory storage
    db = None

# Initialize Flask-Bcrypt for password hashing
bcrypt = Bcrypt(flask_app)

# Initialize Flask-Login
login_manager = LoginManager(flask_app)
login_manager.login_view = 'login'
login_manager.login_message_category = 'info'

# User model for Flask-Login
class User(UserMixin):
    def __init__(self, user_data):
        self.id = str(user_data['_id'])
        self.username = user_data['username']
        self.password = user_data['password']
        self.registered_date = user_data.get('registered_date')
    
    @staticmethod
    def get_by_id(user_id):
        if db is None:
            return None
        user_data = db.users.find_one({'_id': ObjectId(user_id)})
        if user_data is None:
            return None
        return User(user_data)
    
    @staticmethod
    def get_by_username(username):
        if db is None:
            return None
        user_data = db.users.find_one({'username': username})
        if user_data is None:
            return None
        return User(user_data)

# User loader function for Flask-Login
@login_manager.user_loader
def load_user(user_id):
    return User.get_by_id(user_id)

# Ensure the upload folder exists
os.makedirs(flask_app.config['UPLOAD_FOLDER'], exist_ok=True)

# Store active sessions and their state
active_sessions = {}

# Route for the home page
@flask_app.route('/')
def index():
    if current_user.is_authenticated:
        # Get user's chat history if database is available
        chat_history = []
        if db is not None:
            try:
                chats = list(db.chats.find(
                    {"user_id": current_user.id},
                    {"_id": 1, "title": 1, "created_at": 1, "updated_at": 1}
                ).sort("updated_at", -1))
                
                # Format chat history for display
                for chat in chats:
                    chat["id"] = str(chat["_id"])
                    chat["date"] = chat["created_at"].strftime("%m/%d")
                    chat_history.append(chat)
            except Exception as e:
                print(f"Error retrieving chat history: {str(e)}")
        
        return render_template('index.html', chat_history=chat_history)
    else:
        return redirect(url_for('login'))

# Route to view a specific chat (HTML version)
@flask_app.route('/view_chat/<chat_id>')
@login_required
def view_chat(chat_id):
    """Render the chat view for a specific chat"""
    if db is None:
        flash('Database not available', 'danger')
        return redirect(url_for('index'))
    
    try:
        # Verify chat belongs to current user
        chat = db.chats.find_one({
            "_id": ObjectId(chat_id),
            "user_id": current_user.id
        })
        
        if not chat:
            flash('Chat not found', 'danger')
            return redirect(url_for('index'))
        
        # Get messages for this chat
        messages = list(db.messages.find(
            {"chat_id": chat_id}
        ).sort("timestamp", 1))
        
        # Format messages for display
        for msg in messages:
            if "timestamp" in msg:
                msg["time"] = msg["timestamp"].strftime("%H:%M")
            if "image_path" in msg and msg["image_path"]:
                # Convert relative path to absolute URL if needed
                if not msg["image_path"].startswith(("http://", "https://")):
                    msg["image_path"] = url_for('static', filename=msg["image_path"])
                    
            # Improve message content formatting for better readability
            if "content" in msg:
                content = msg["content"]
                # Only format if content doesn't already have HTML structure
                if "<p>" not in content and "<div>" not in content:
                    # Format paragraphs - split by double newlines
                    paragraphs = content.split("\n\n")
                    formatted_paragraphs = []
                    
                    for paragraph in paragraphs:
                        # Handle bullet points
                        if "\n* " in paragraph or "\n- " in paragraph:
                            lines = paragraph.split("\n")
                            list_started = False
                            current_html = ""
                            
                            for line in lines:
                                if line.startswith("* ") or line.startswith("- "):
                                    if not list_started:
                                        if current_html:
                                            formatted_paragraphs.append(f"<p>{current_html}</p>")
                                            current_html = ""
                                        formatted_paragraphs.append("<ul>")
                                        list_started = True
                                    formatted_paragraphs.append(f"<li>{line[2:]}</li>")
                                else:
                                    if list_started:
                                        formatted_paragraphs.append("</ul>")
                                        list_started = False
                                    if line:
                                        current_html += line + " "
                            
                            if current_html:
                                formatted_paragraphs.append(f"<p>{current_html}</p>")
                            if list_started:
                                formatted_paragraphs.append("</ul>")
                        else:
                            # Regular paragraph
                            formatted_paragraphs.append(f"<p>{paragraph}</p>")
                    
                    # Handle bold and italics formatting
                    formatted_content = "".join(formatted_paragraphs)
                    # Replace bold (**text**) with <strong>text</strong>
                    formatted_content = re.sub(r'\*\*(.*?)\*\*', r'<strong>\1</strong>', formatted_content)
                    # Replace italic (*text*) with <em>text</em>
                    formatted_content = re.sub(r'\*(.*?)\*', r'<em>\1</em>', formatted_content)
                    
                    msg["content"] = formatted_content
        
        # Get user's chat history for the sidebar
        chat_history = []
        chats = list(db.chats.find(
            {"user_id": current_user.id},
            {"_id": 1, "title": 1, "created_at": 1, "updated_at": 1}
        ).sort("updated_at", -1))
        
        # Format chat history for display
        for ch in chats:
            ch["id"] = str(ch["_id"])
            ch["date"] = ch["created_at"].strftime("%m/%d")
            chat_history.append(ch)
        
        return render_template('index.html', 
                              chat_history=chat_history, 
                              messages=messages, 
                              chat_id=chat_id, 
                              active_chat_id=chat_id)
    except Exception as e:
        print(f"Error viewing chat: {str(e)}")
        flash(f"Error loading chat: {str(e)}", "danger")
        return redirect(url_for('index'))

# User registration route
@flask_app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    
    if request.method == 'POST':
        username = request.form.get('username').strip()
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        
        # Basic validation
        if not username or not password or not confirm_password:
            flash('All fields are required', 'danger')
            return render_template('register.html')
        
        if password != confirm_password:
            flash('Passwords do not match', 'danger')
            return render_template('register.html')
        
        # Check if database is available
        if db is None:
            flash('Database not available', 'danger')
            return render_template('register.html')
            
        # Check if username already exists
        existing_user = db.users.find_one({'username': username})
        if existing_user is not None:
            flash('Username already taken', 'danger')
            return render_template('register.html')
        
        # Create new user
        try:
            hashed_password = bcrypt.generate_password_hash(password).decode('utf-8')
            new_user = {
                'username': username,
                'password': hashed_password,
                'registered_date': datetime.datetime.utcnow()
            }
            user_id = db.users.insert_one(new_user).inserted_id
            
            # Login the new user
            user = User(new_user)
            user.id = str(user_id)  # Manually set the ID
            login_user(user)
            
            flash(f'Account created for {username}!', 'success')
            return redirect(url_for('index'))
        except Exception as e:
            flash(f'Error creating account: {str(e)}', 'danger')
            return render_template('register.html')
    
    return render_template('register.html')

# User login route
@flask_app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    
    if request.method == 'POST':
        username = request.form.get('username').strip()
        password = request.form.get('password')
        remember = request.form.get('remember') == 'on'
        
        # Check if database is available
        if db is None:
            flash('Database not available', 'danger')
            return render_template('login.html')
            
        # Validate user
        try:
            user_data = db.users.find_one({'username': username})
            if user_data is not None and bcrypt.check_password_hash(user_data['password'], password):
                user = User(user_data)
                login_user(user, remember=remember)
                flash(f'Welcome back, {username}!', 'success')
                
                # Redirect to the requested page or default to index
                next_page = request.args.get('next')
                return redirect(next_page) if next_page else redirect(url_for('index'))
            else:
                flash('Login unsuccessful. Please check username and password', 'danger')
        except Exception as e:
            flash(f'Error during login: {str(e)}', 'danger')
    
    return render_template('login.html')

# User logout route
@flask_app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out', 'info')
    return redirect(url_for('login'))

# Unified API endpoint for all queries
@flask_app.route('/query', methods=['POST'])
def query():
    print("Query endpoint called")
    
    # Check if there's any form data
    if not request.form and not request.files:
        print("No data provided in request")
        return jsonify({'error': 'No data provided'}), 400
    
    try:
        # Get query text
        query_text = request.form.get('query', '').strip()
        print(f"Query text: {query_text}")
        
        # Get or create session ID
        session_id = request.form.get('session_id', str(uuid.uuid4()))
        print(f"Session ID: {session_id}")
        
        # Get chat ID if provided
        chat_id = request.form.get('chat_id')
        print(f"Chat ID: {chat_id}")
        
        # Check for image
        image_path = None
        saved_image_path = None
        if 'image' in request.files:
            image_file = request.files['image']
            if image_file.filename != '':
                # Save the uploaded image to a temporary file
                filename = secure_filename(f"{session_id}_{image_file.filename}")
                image_path = os.path.join(flask_app.config['UPLOAD_FOLDER'], filename)
                image_file.save(image_path)
                print(f"Image saved to {image_path}")
                
                # If we have a database and user is authenticated, save a copy of the image
                if db is not None and current_user.is_authenticated:
                    try:
                        # Save the image to a permanent location
                        permanent_filename = f"{datetime.datetime.utcnow().strftime('%Y%m%d%H%M%S')}_{secure_filename(image_file.filename)}"
                        permanent_path = os.path.join('static', 'uploads', permanent_filename)
                        
                        # Ensure the directory exists
                        os.makedirs(os.path.join('static', 'uploads'), exist_ok=True)
                        
                        # Copy the file
                        import shutil
                        shutil.copy2(image_path, permanent_path)
                        
                        # Save the path for database storage
                        saved_image_path = f"uploads/{permanent_filename}"
                    except Exception as e:
                        print(f"Failed to save permanent copy of image: {e}")
        
        # Initialize state for the query
        state = AgentState(
            query=query_text,
            parallel_query=query_text,
            optimized_query="",
            image_path=image_path,
            user_info={},
            prediction=None,
            classification=None,
            confidence=None,
            research_context=None,
            tavily_context=None,
            final_context=None,
            answer=None,
            done=False,
            route=None,
            search_results=None,
            db_results=None
        )
        
        # Database operations for chat history
        new_chat_created = False
        chat_title = None
        
        # If user is authenticated and database is available
        if current_user.is_authenticated and db is not None:
            try:
                # Save the user's message
                now = datetime.datetime.utcnow()
                
                # Get or create a chat
                if not chat_id:
                    # Create a new chat
                    chat = {
                        "user_id": current_user.id,
                        "title": query_text[:20] + ("..." if len(query_text) > 20 else ""),  # Use first 20 chars of query as title
                        "created_at": now,
                        "updated_at": now
                    }
                    result = db.chats.insert_one(chat)
                    chat_id = str(result.inserted_id)
                    new_chat_created = True
                    chat_title = chat["title"]
                else:
                    # Update existing chat's timestamp
                    db.chats.update_one(
                        {"_id": ObjectId(chat_id)},
                        {"$set": {"updated_at": now}}
                    )
                    # Get the chat title
                    chat = db.chats.find_one({"_id": ObjectId(chat_id)})
                    if chat is not None:
                        chat_title = chat.get("title")
                
                # Save the user message
                user_message = {
                    "chat_id": chat_id,
                    "role": "user",
                    "content": query_text,
                    "timestamp": now,
                }
                
                # Add image path if available
                if saved_image_path:
                    user_message["image_path"] = saved_image_path
                
                db.messages.insert_one(user_message)
                
            except Exception as e:
                print(f"Error saving chat history: {str(e)}")
        
        # Special handling for fitness-related queries to prevent terminal interaction
        # First, check if the query is fitness-related with a simple keyword check
        # (this is a basic check before routing to prevent terminal prompts)
        fitness_keywords = ["fitness", "fit", "health", "exercise", "workout", "bmi", 
                            "weight", "diet", "fat", "muscle", "cardio", "gym",
                            "my fitness", "am i fit", "fitness level", "heart rate"]
        
        is_fitness_query = any(keyword.lower() in query_text.lower() for keyword in fitness_keywords)
        
        if is_fitness_query:
            # Create a session for this fitness query
            active_sessions[session_id] = {
                'route': 'fitness',
                'fitness_data': {},
                'query': query_text,
                'current_step': 0,  # Track which step we're on in the fitness question sequence
                'total_steps': len(REQUIRED_FIELDS),  # Total number of required fields
                'chat_id': chat_id  # Store the chat ID
            }
            
            answer = "To provide a fitness assessment, I need some information. What is your age in years?"
            
            # Save the bot's response if we have a database and chat
            if current_user.is_authenticated and db is not None and chat_id:
                try:
                    bot_message = {
                        "chat_id": chat_id,
                        "role": "assistant",
                        "content": answer,
                        "timestamp": datetime.datetime.utcnow()
                    }
                    db.messages.insert_one(bot_message)
                except Exception as e:
                    print(f"Error saving bot response to chat history: {str(e)}")
            
            # Return a request for the first piece of information (age)
            return jsonify({
                'type': 'fitness_followup',
                'question': answer,
                'field': 'age',
                'current_step': 1,  # First step
                'total_steps': len(REQUIRED_FIELDS),  # Total number of steps
                'chat_id': chat_id,
                'chat_title': chat_title if new_chat_created else None
            })
        
        # Check for greeting patterns
        greeting_patterns = ["hello", "hi", "hey", "greetings", "good morning", "good afternoon", "good evening"]
        query_lower = query_text.lower()
        
        # Check for skin-related queries without an image
        skin_keywords = ["skin", "rash", "acne", "mole", "spot", "dermatitis", "eczema", "dermatology", 
                        "pimple", "lesion", "my skin", "skin condition", "skin problem", "skin issue"]
        
        is_skin_query = any(keyword.lower() in query_lower for keyword in skin_keywords)
        
        if any(greeting in query_lower for greeting in greeting_patterns) and len(query_text.split()) <= 5:
            # Simple greeting - provide a direct welcome response
            answer = "Hello! I'm your Healthcare Assistant. I can help you with:\n\n" + \
                    "• Answering first aid and medical questions\n" + \
                    "• Predicting your fitness level based on your information\n" + \
                    "• Analyzing skin conditions from images\n\n" + \
                    "How can I help you today?"
                
            # Save the bot's response if we have a database and chat
            if current_user.is_authenticated and db is not None and chat_id:
                try:
                    bot_message = {
                        "chat_id": chat_id,
                        "role": "assistant",
                        "content": answer,
                        "timestamp": datetime.datetime.utcnow()
                    }
                    db.messages.insert_one(bot_message)
                except Exception as e:
                    print(f"Error saving bot response to chat history: {str(e)}")
                
            return jsonify({
                'type': 'final_answer',
                'answer': answer,
                'chat_id': chat_id,
                'chat_title': chat_title if new_chat_created else None
            })
        elif is_skin_query and not image_path:
            # Skin-related query but no image was uploaded
            answer = "It seems you're asking about a skin condition, but you haven't provided an image. " + \
                    "To analyze skin conditions properly, I need a clear photo. Please upload an image of " + \
                    "the skin area you'd like me to analyze, and I'll provide an assessment."
                
            # Save the bot's response if we have a database and chat
            if current_user.is_authenticated and db is not None and chat_id:
                try:
                    bot_message = {
                        "chat_id": chat_id,
                        "role": "assistant",
                        "content": answer,
                        "timestamp": datetime.datetime.utcnow()
                    }
                    db.messages.insert_one(bot_message)
                except Exception as e:
                    print(f"Error saving bot response to chat history: {str(e)}")
                
            return jsonify({
                'type': 'final_answer',
                'answer': answer,
                'chat_id': chat_id,
                'chat_title': chat_title if new_chat_created else None
            })
        else:
            # For all other queries, proceed with normal processing
            result = app.invoke(state)
            
            # Clean up the image file if it exists
            if image_path and os.path.exists(image_path):
                try:
                    os.remove(image_path)
                except Exception as e:
                    print(f"Failed to remove temporary image file: {e}")
        
        # Check if the router sent us to the fitness path
        if result.get("route") == "fitness":
            # This is a fitness query, we need to start collecting information
            # Store the current state in the session
            active_sessions[session_id] = {
                'route': 'fitness',
                'fitness_data': result.get('user_info', {}) or {},
                'query': query_text,
                'chat_id': chat_id  # Store the chat ID
            }
            
            # Check if we already got an answer (which would be a follow-up question)
            if result.get("answer"):
                answer = result.get("answer", "")
                
                # If we don't have an answer or the answer is not clearly a question,
                # let's create a standard first question for age
                if not answer or "?" not in answer:
                    answer = "To provide a fitness assessment, I need some information. What is your age in years?"
                
            else:
                # No answer in the result, create a first question for age
                answer = "To provide a fitness assessment, I need some information. What is your age in years?"
            
            # Map of keywords to field names
            field_map = {
                "age": "age",
                "height": "height_cm",
                "weight": "weight_kg",
                "gender": "gender",
                "heart rate": "heart_rate",
                "blood pressure": "blood_pressure",
                "sleep": "sleep_hours",
                "nutrition": "nutrition_quality",
                "activity": "activity_index",
                "smoke": "smokes"
            }
            
            # Determine which field is being asked
            asked_field = None
            for key, field in field_map.items():
                if key.lower() in answer.lower():
                    asked_field = field
                    break
            
            # If we can't determine the field but we're at the beginning,
            # assume we're asking for age first
            if not asked_field and not active_sessions[session_id]['fitness_data']:
                asked_field = "age"
            
            # Save the bot's response if we have a database and chat
            if current_user.is_authenticated and db is not None and chat_id:
                try:
                    bot_message = {
                        "chat_id": chat_id,
                        "role": "assistant",
                        "content": answer,
                        "timestamp": datetime.datetime.utcnow()
                    }
                    db.messages.insert_one(bot_message)
                except Exception as e:
                    print(f"Error saving bot response to chat history: {str(e)}")
            
            if asked_field:
                return jsonify({
                    'type': 'fitness_followup',
                    'question': answer,
                    'field': asked_field,
                    'chat_id': chat_id,
                    'chat_title': chat_title if new_chat_created else None
                })
            else:
                # If we can't determine the field, just return the answer
                return jsonify({
                    'type': 'final_answer',
                    'answer': answer,
                    'chat_id': chat_id,
                    'chat_title': chat_title if new_chat_created else None
                })
        elif result and isinstance(result, dict) and "answer" in result and result["answer"]:
            # Regular answer
            answer = result["answer"]
            
            # Save the bot's response if we have a database and chat
            if current_user.is_authenticated and db is not None and chat_id:
                try:
                    bot_message = {
                        "chat_id": chat_id,
                        "role": "assistant",
                        "content": answer,
                        "timestamp": datetime.datetime.utcnow()
                    }
                    db.messages.insert_one(bot_message)
                except Exception as e:
                    print(f"Error saving bot response to chat history: {str(e)}")
            
            return jsonify({
                'type': 'final_answer',
                'answer': answer,
                'chat_id': chat_id,
                'chat_title': chat_title if new_chat_created else None
            })
        else:
            # Fallback answer
            answer = "I'm not sure how to help with that query. Please try asking about fitness, skin conditions, or first aid."
            
            # Save the bot's response if we have a database and chat
            if current_user.is_authenticated and db is not None and chat_id:
                try:
                    bot_message = {
                        "chat_id": chat_id,
                        "role": "assistant",
                        "content": answer,
                        "timestamp": datetime.datetime.utcnow()
                    }
                    db.messages.insert_one(bot_message)
                except Exception as e:
                    print(f"Error saving bot response to chat history: {str(e)}")
            
            return jsonify({
                'type': 'final_answer',
                'answer': answer,
                'chat_id': chat_id,
                'chat_title': chat_title if new_chat_created else None
            })
    
    except Exception as e:
        import traceback
        error_traceback = traceback.format_exc()
        print(f"Error processing query: {str(e)}")
        print(f"Error traceback: {error_traceback}")
        
        # Provide a user-friendly error message instead of showing technical details
        if str(e) == "__end__" or str(e) == "EOF":
            # This is likely due to a simple query that the model couldn't route properly
            answer = "Hello! I'm your Healthcare Assistant. I can help you with first aid information, " + \
                    "fitness assessments, and skin condition analysis. How can I assist you today?"
        else:
            answer = "I encountered an issue while processing your request. Please try asking about " + \
                    "first aid, fitness assessments, or skin conditions. If you're asking about skin, " + \
                    "please upload a photo for better assistance."
            
            # Include error details for debugging if in debug mode
            if flask_app.debug:
                answer += f"<br><br>Debug info: {str(e)}"
        
        return jsonify({
            'type': 'final_answer',
            'answer': answer,
            'error': str(e)
        }), 200  # Return 200 instead of 500 for a smoother user experience

# Chat routes
@flask_app.route('/chat/<chat_id>')
@login_required
def chat(chat_id):
    """Get a specific chat by ID"""
    if db is None:
        return jsonify({"error": "Database not available"}), 500
    
    try:
        # Verify chat belongs to current user
        chat = db.chats.find_one({
            "_id": ObjectId(chat_id),
            "user_id": current_user.id
        })
        
        if not chat:
            return jsonify({"error": "Chat not found"}), 404
        
        # Get messages for this chat
        messages = list(db.messages.find(
            {"chat_id": chat_id},
            {"_id": 0, "role": 1, "content": 1, "timestamp": 1, "image_path": 1}
        ).sort("timestamp", 1))
        
        # Format messages for display
        for msg in messages:
            if "timestamp" in msg:
                msg["time"] = msg["timestamp"].strftime("%H:%M")
            if "image_path" in msg and msg["image_path"]:
                # Convert relative path to absolute URL if needed
                if not msg["image_path"].startswith(("http://", "https://")):
                    msg["image_path"] = url_for('static', filename=msg["image_path"])
        
        return jsonify({
            "chat": {
                "id": str(chat["_id"]),
                "title": chat["title"],
                "created_at": chat["created_at"].strftime("%Y-%m-%d %H:%M:%S"),
                "updated_at": chat.get("updated_at", chat["created_at"]).strftime("%Y-%m-%d %H:%M:%S")
            },
            "messages": messages
        })
    
    except Exception as e:
        print(f"Error retrieving chat: {str(e)}")
        return jsonify({"error": f"Failed to retrieve chat: {str(e)}"}), 500

@flask_app.route('/chats')
@login_required
def get_chats():
    """Get all chats for the current user"""
    if db is None:
        return jsonify({"error": "Database not available"}), 500
    
    try:
        # Get all chats for the current user
        chats = list(db.chats.find(
            {"user_id": current_user.id},
            {"_id": 1, "title": 1, "created_at": 1, "updated_at": 1}
        ).sort("updated_at", -1))
        
        # Format chats for display
        formatted_chats = []
        for chat in chats:
            formatted_chats.append({
                "id": str(chat["_id"]),
                "title": chat["title"],
                "date": chat["created_at"].strftime("%m/%d"),
                "created_at": chat["created_at"].strftime("%Y-%m-%d %H:%M:%S"),
                "updated_at": chat.get("updated_at", chat["created_at"]).strftime("%Y-%m-%d %H:%M:%S")
            })
        
        return jsonify({"chats": formatted_chats})
    
    except Exception as e:
        print(f"Error retrieving chats: {str(e)}")
        return jsonify({"error": f"Failed to retrieve chats: {str(e)}"}), 500

@flask_app.route('/chat', methods=['POST'])
@login_required
def create_chat():
    """Create a new chat"""
    if db is None:
        return jsonify({"error": "Database not available"}), 500
    
    try:
        # Get the title from request
        data = request.json
        title = data.get('title', 'New Chat')
        
        # Create chat document
        now = datetime.datetime.utcnow()
        chat = {
            "user_id": current_user.id,
            "title": title,
            "created_at": now,
            "updated_at": now
        }
        
        # Insert into database
        result = db.chats.insert_one(chat)
        
        # Return the new chat ID
        return jsonify({
            "id": str(result.inserted_id),
            "title": title,
            "created_at": now.strftime("%Y-%m-%d %H:%M:%S")
        })
    
    except Exception as e:
        print(f"Error creating chat: {str(e)}")
        return jsonify({"error": f"Failed to create chat: {str(e)}"}), 500
        
@flask_app.route('/chat/<chat_id>', methods=['DELETE'])
@login_required
def delete_chat(chat_id):
    """Delete a chat and its messages"""
    if db is None:
        return jsonify({"error": "Database not available"}), 500
    
    try:
        # Verify chat belongs to current user
        chat = db.chats.find_one({
            "_id": ObjectId(chat_id),
            "user_id": current_user.id
        })
        
        if not chat:
            return jsonify({"error": "Chat not found or unauthorized"}), 404
        
        # Delete the chat and all associated messages
        db.messages.delete_many({"chat_id": chat_id})
        db.chats.delete_one({"_id": ObjectId(chat_id)})
        
        return jsonify({"success": True, "message": "Chat deleted successfully"})
    
    except Exception as e:
        print(f"Error deleting chat: {str(e)}")
        return jsonify({"error": f"Failed to delete chat: {str(e)}"}), 500

# API endpoint for fitness follow-up questions
@flask_app.route('/fitness_followup', methods=['POST'])
def fitness_followup():
    data = request.json
    
    if not data:
        return jsonify({'error': 'No data provided'}), 400
    
    try:
        # Get session ID
        session_id = data.get('session_id')
        if not session_id or session_id not in active_sessions:
            return jsonify({
                'type': 'final_answer',
                'answer': "I couldn't find your session. Please start a new conversation."
            }), 400
        
        # Get session data
        session_data = active_sessions[session_id]
        
        # Get chat ID
        chat_id = data.get('chat_id') or session_data.get('chat_id')
        
        # Update fitness data with new value
        field = data.get('field')
        value = data.get('value')
        
        # Save user's response to chat history if we have a database and chat
        if current_user.is_authenticated and db is not None and chat_id:
            try:
                user_message = {
                    "chat_id": chat_id,
                    "role": "user",
                    "content": value,
                    "timestamp": datetime.datetime.utcnow()
                }
                db.messages.insert_one(user_message)
                
                # Update chat's timestamp
                db.chats.update_one(
                    {"_id": ObjectId(chat_id)},
                    {"$set": {"updated_at": datetime.datetime.utcnow()}}
                )
            except Exception as e:
                print(f"Error saving user response to chat history: {str(e)}")
        
        if field and value:
            # Convert value to appropriate type
            if field in ['age', 'heart_rate', 'nutrition_quality', 'activity_index', 'smokes']:
                value = int(value)
            elif field in ['height_cm', 'weight_kg', 'sleep_hours']:
                value = float(value)
            elif field == 'gender':
                value = 1 if value.lower() in ['male', 'm', 'man', 'boy'] else 0
            
            # Update fitness data
            session_data['fitness_data'][field] = value
        
        # Check if we have all required fields
        missing_fields = [f for f in REQUIRED_FIELDS if f not in session_data['fitness_data'] or session_data['fitness_data'][f] is None]
        
        if missing_fields:
            # We still need more fields - create a state with current data
            original_query = session_data.get('query', 'Fitness assessment')
            
            # Create user_info dictionary with current data
            user_info = session_data['fitness_data']
            
            # Initialize state for next fitness follow-up
            state = AgentState(
                query=original_query,
                parallel_query=original_query,
                optimized_query="",
                image_path=None,
                user_info=user_info,
                prediction=None,
                classification=None,
                confidence=None,
                research_context=None,
                tavily_context=None,
                final_context=None,
                answer=None,
                done=False,
                route="fitness",  # Pre-route to fitness workflow
                search_results=None,
                db_results=None
            )
            
            # Don't run the whole workflow yet - just determine the next field to ask for
            # We'll simply find the first missing field in our required fields list
            
            # Define the sequence of questions in the desired order
            field_sequence = [
                "age",
                "gender",
                "height_cm",
                "weight_kg", 
                "heart_rate",
                "blood_pressure",
                "sleep_hours",
                "nutrition_quality",
                "activity_index",
                "smokes"
            ]
            
            # Find the next field to ask in the sequence
            next_field = None
            for field in field_sequence:
                if field not in user_info or user_info[field] is None:
                    next_field = field
                    break
                    
            # Define question templates for each field
            field_questions = {
                "age": "What is your age in years?",
                "gender": "What is your gender (male/female)?",
                "height_cm": "What is your height in centimeters?",
                "weight_kg": "What is your weight in kilograms?",
                "heart_rate": "What is your resting heart rate in beats per minute?",
                "blood_pressure": "What is your blood pressure (e.g., 120/80)?",
                "sleep_hours": "How many hours do you sleep on average per night?",
                "nutrition_quality": "On a scale of 1-10, how would you rate your nutrition quality?",
                "activity_index": "On a scale of 0-5, how would you rate your activity level?",
                "smokes": "Do you smoke? (yes/no)"
            }
            
            if next_field:
                # Get the appropriate question for this field
                answer = field_questions.get(next_field, f"Please provide your {next_field}")
                
                # Update session data
                active_sessions[session_id]['fitness_data'] = user_info
                
                # Save the chat ID in the session data
                if chat_id:
                    active_sessions[session_id]['chat_id'] = chat_id
                
                # Calculate current step based on how many fields we've already collected
                collected_fields_count = sum(1 for field in field_sequence if field in user_info and user_info[field] is not None)
                current_step = collected_fields_count + 1
                
                # Save the bot's response if we have a database and chat
                if current_user.is_authenticated and db is not None and chat_id:
                    try:
                        bot_message = {
                            "chat_id": chat_id,
                            "role": "assistant",
                            "content": answer,
                            "timestamp": datetime.datetime.utcnow()
                        }
                        db.messages.insert_one(bot_message)
                    except Exception as e:
                        print(f"Error saving bot response to chat history: {str(e)}")
                
                # We already know which field to ask for (next_field)
                return jsonify({
                    'type': 'fitness_followup',
                    'question': answer,
                    'field': next_field,
                    'current_step': current_step,
                    'total_steps': len(field_sequence),
                    'chat_id': chat_id
                })
            
        # If we have all fields or couldn't determine what to ask next, proceed with final assessment
        user_info = session_data['fitness_data']
        
        # Generate a descriptive query from the collected data
        gender_text = "male" if user_info.get('gender', 1) == 1 else "female"
        query = f"I'm {user_info.get('age', 30)} years old, {gender_text}, {user_info.get('weight_kg', 70)}kg, {user_info.get('height_cm', 170)}cm tall."
        
        # Add other information
        if 'heart_rate' in user_info:
            query += f" My heart rate is {user_info['heart_rate']} bpm."
        
        if 'blood_pressure' in user_info:
            query += f" My blood pressure is {user_info['blood_pressure']}."
        
        if 'sleep_hours' in user_info:
            query += f" I sleep {user_info['sleep_hours']} hours per night."
        
        if 'nutrition_quality' in user_info:
            query += f" My nutrition quality is {user_info['nutrition_quality']}/10."
        
        if 'activity_index' in user_info:
            query += f" My activity level is {user_info['activity_index']}/5."
        
        if 'smokes' in user_info and user_info['smokes'] == 1:
            query += " I smoke."
        
        # Initialize state for the final fitness assessment
        state = AgentState(
            query=query,
            parallel_query=query,
            optimized_query="",
            image_path=None,
            user_info=user_info,
            prediction=None,
            classification=None,
            confidence=None,
            research_context=None,
            tavily_context=None,
            final_context=None,
            answer=None,
            done=False,
            route="fitness",  # Pre-route to fitness workflow
            search_results=None,
            db_results=None
        )
        
        # Process the final fitness assessment, but bypass the normal workflow
        # to prevent terminal input prompts
        
        # First, ensure we have all needed fields
        if all(field in user_info for field in REQUIRED_FIELDS):
            try:
                # Manual workflow without the interactive terminal prompts
                # First run the prediction node
                updated_state = fitness_predictor_node(state)
                
                # Then run the answer node
                final_state = fitness_answer_node(updated_state)
                
                # Extract the result
                answer = final_state.get("answer", "Sorry, I couldn't generate a fitness assessment.")
                prediction = final_state.get("prediction")
                
                # Save the bot's final response if we have a database and chat
                if current_user.is_authenticated and db is not None and chat_id:
                    try:
                        bot_message = {
                            "chat_id": chat_id,
                            "role": "assistant",
                            "content": answer,
                            "timestamp": datetime.datetime.utcnow()
                        }
                        db.messages.insert_one(bot_message)
                        
                        # Update chat title to include fitness assessment
                        db.chats.update_one(
                            {"_id": ObjectId(chat_id)},
                            {"$set": {
                                "title": f"Fitness Assessment ({user_info.get('age')}y, {gender_text})",
                                "updated_at": datetime.datetime.utcnow()
                            }}
                        )
                    except Exception as e:
                        print(f"Error saving final fitness assessment to chat history: {str(e)}")
            except Exception as e:
                print(f"Error in manual fitness workflow: {str(e)}")
                answer = f"There was an error processing your fitness data: {str(e)}"
        else:
            # Missing fields after all our collection
            missing = [f for f in REQUIRED_FIELDS if f not in user_info]
            answer = f"I'm missing some important information: {', '.join(missing)}. Please try again."
        
        # Clear session data
        active_sessions.pop(session_id, None)
        
        # Return the result
        return jsonify({
            'type': 'final_answer',
            'answer': answer,
            'chat_id': chat_id
        })
    
    except Exception as e:
        print(f"Error processing fitness follow-up: {str(e)}")
        return jsonify({
            'type': 'final_answer',
            'answer': f"Sorry, there was an error processing your fitness information: {str(e)}"
        }), 500

# Route for serving static files (if needed)
@flask_app.route('/static/<path:path>')
def serve_static(path):
    return send_from_directory('static', path)

# API for checking status of ongoing processes
@flask_app.route('/status/<session_id>', methods=['GET'])
def check_status(session_id):
    # This is a placeholder for a more complex status system
    # In a real application, you might track the progress of long-running tasks
    if session_id in active_sessions:
        return jsonify({
            'status': 'processing',
            'route': active_sessions[session_id].get('route', 'unknown')
        })
    else:
        return jsonify({
            'status': 'not_found'
        })

# Original CLI function (kept for backward compatibility)
def main_cli():
    """Main entry point for the healthcare assistant application with CLI support."""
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

# Main function with web UI support
def main():
    """Main entry point for the healthcare assistant application."""
    # Check if we should run in CLI or web UI mode
    # If no arguments or with "--web" flag, run web UI
    if len(sys.argv) <= 1 or "--web" in sys.argv:
        # Run the Flask app
        host = '0.0.0.0' if "--public" in sys.argv else '127.0.0.1'
        port = 5000
        print(f"\n🌐 Starting Healthcare Assistant Web UI on http://{host}:{port}")
        print("To access the application, open your browser and navigate to the URL above")
        print("Press Ctrl+C to stop the server")
        flask_app.run(host=host, port=port, debug="--debug" in sys.argv)
    else:
        # Run in CLI mode
        main_cli()

if __name__ == "__main__":
    main()