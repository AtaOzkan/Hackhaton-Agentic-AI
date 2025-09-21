# Healthcare Assistant

A comprehensive healthcare assistant web application with three main functionalities:

1. **First Aid Information**: Get reliable first aid information through a RAG (Retrieval-Augmented Generation) system
2. **Fitness Assessment**: Receive personalized fitness evaluations based on your health metrics
3. **Skin Condition Analysis**: Upload images for skin condition analysis and receive feedback

## Features

### First Aid Information System
- Uses RAG technology to provide accurate first aid information from trusted sources
- Searches a local database of first aid documents
- Supplements information with web searches via Tavily API
- Provides step-by-step instructions for medical emergencies

### Fitness Assessment
- Collects comprehensive health metrics including:
  - Age, gender, height, weight
  - Resting heart rate, blood pressure
  - Sleep patterns, nutrition quality
  - Activity level, smoking status
- Analyzes your data through a trained machine learning model
- Provides personalized fitness recommendations

### Skin Condition Analysis
- Upload images of skin conditions for AI analysis
- Uses a ResNet-based image classification model
- Provides information about detected skin conditions
- Offers treatment suggestions and recommendations

### Web Application
- User account system with secure authentication
- Chat history and conversation management
- Mobile-responsive interface with dark/light mode
- Image upload capabilities
- MongoDB integration for data persistence

## Architecture

The application uses a modular architecture with the following components:

- **Flask Web Framework**: Handles HTTP requests, user authentication, and serves the UI
- **LangGraph**: Orchestrates the workflow between different components
- **MongoDB**: Stores user data, chat history, and messages
- **Machine Learning Models**:
  - Fitness classifier model for health assessments
  - ResNet-based model for skin condition classification
- **RAG System**: Retrieves information from first aid documents and web sources

## Installation

### Prerequisites
- Python 3.10 or higher
- MongoDB Atlas account
- Tavily API key (for web search functionality)

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd healthcare-assistant
```

2. Create and activate a virtual environment:
```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Configure environment variables:
   - Create a `.env` file with the following:
   ```
   MONGODB_URI=your_mongodb_connection_string
   TAVILY_API_KEY=your_tavily_api_key
   ```

5. Start the application:
```bash
python main_web.py --web
```

## Usage

### Web Interface

1. Open your browser and navigate to `http://localhost:5000`
2. Create an account or log in
3. Start a new conversation by selecting "New Chat"
4. Use the interface to:
   - Ask first aid questions
   - Submit fitness information for assessment
   - Upload images for skin condition analysis

### Command Line Interface

The application also supports a CLI mode:
```bash
python main_web.py "What should I do for a burn?"
```

With an image:
```bash
python main_web.py "What is this skin condition?" path/to/image.jpg
```

## Models and Data

### Fitness Model
- Located in `resources/fitness_model.pkl`
- Trained on health metrics to predict fitness levels
- Uses features like age, BMI, heart rate, etc.

### Skin Condition Model
- ResNet50-based model located in `resources/skin_classifier_resnet50.pth`
- Classifies various skin conditions from images

### First Aid Knowledge Base
- RAG database stored in `hackhaton_db/`
- Contains indexed first aid documents and medical information

## Workflow

The application uses a directed graph workflow system to handle queries:

1. **Router**: Determines the type of query (first aid, fitness, skin)
2. **First Aid Path**: Optimizes query → Performs search → Formats context → Generates answer
3. **Fitness Path**: Collects user info → Predicts fitness → Generates personalized advice
4. **Skin Path**: Classifies image → Analyzes confidence → Provides condition information

## File Structure

- `main_web.py`: Flask web application entry point
- `workflow_clean.py`: LangGraph workflow definitions
- `node_clean.py`: Node implementations for various functionalities
- `model.py`: Language model integrations
- `fitness_class.py`: Fitness classifier implementation
- `resnet_training.py`: Skin condition classifier
- `state_clean.py`: State definitions for the workflow
- `tavily_client_api.py`: Web search integration
- `templates/`: HTML templates for the web interface
- `static/`: CSS, JavaScript and static files
- `resources/`: ML models and other resources
- `data/`: First aid documents and training data

## Customization

### Adjusting Confidence Threshold
The skin classifier's confidence threshold can be adjusted in `node_clean.py`:

```python
def analyzer(state: AgentState):
    confidence_threshold = 0.50  # Adjust this value (0.0 to 1.0)
    ...
```


