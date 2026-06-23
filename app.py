from flask import Flask, render_template, request, jsonify
import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

app = Flask(__name__)

# Global variables for the medical bot
medical_bot = None

class MedicalBotForFlask:
    def __init__(self, db_path="vectorstore/db_faiss"):
        self.db_path = db_path
        self.db = None
        self.embedding_model = None
        self.is_loaded = False
        self.load_database()
    
    def load_database(self):
        """Load the vector database"""
        try:
            print("Loading embedding model...")
            self.embedding_model = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={'device': 'cpu'}
            )
            
            print("Loading vector database...")
            self.db = FAISS.load_local(
                self.db_path, 
                self.embedding_model, 
                allow_dangerous_deserialization=True
            )
            print("✓ Database loaded successfully!")
            self.is_loaded = True
            
        except Exception as e:
            print(f"✗ Error loading database: {e}")
            self.is_loaded = False
            return False
        
        return True
    
    def search_documents(self, query, k=3):
        """Search for relevant documents"""
        if not self.db or not self.is_loaded:
            return []
        
        try:
            docs = self.db.similarity_search(query, k=k)
            return docs
        except Exception as e:
            print(f"Error searching documents: {e}")
            return []
    
    def generate_response(self, query):
        """Generate response based on query and documents from books"""
        if not self.is_loaded:
            return ("Sorry, the medical database is not available. Please make sure you've created the vector database by running create_memory_for_llm.py first.")
        
        # Search for relevant documents
        docs = self.search_documents(query, k=3)
        
        if not docs:
            return (f"I couldn't find specific information about '{query}' in the medical books. "
                   "This might be because the topic isn't covered in detail or needs different keywords. "
                   "Please try rephrasing your question or consult with a healthcare professional.")
        
        # Extract relevant text from documents
        context_parts = []
        for doc in docs:
            # Get meaningful chunks of text
            content = doc.page_content.strip()
            if content and len(content) > 30:  # Only include substantial content
                context_parts.append(content[:400])  # Limit each chunk
        
        if not context_parts:
            return ("I found some references but couldn't extract clear information. "
                   "Please try rephrasing your question or consult with a healthcare professional.")
        
        # Build response
        response = "Based on the medical books, here's what I found:\n\n"
        
        # Add the most relevant information
        main_context = context_parts[0]
        response += f" \n{main_context}\n\n"
        
        # Add additional context if available
        if len(context_parts) > 1:
            additional_context = context_parts[1][:200]
            response += f"Additionally, \n{additional_context}\n\n"
        
        # Add medical guidance based on keywords
        medical_advice = self.get_medical_guidance(query.lower())
        if medical_advice:
            response += f"I'll suggest you to, {medical_advice}\n\n"
        
        # Add disclaimer
        response += (" Important:*** This information is for educational purposes only. "
                    "Always consult with qualified healthcare professionals for proper diagnosis, treatment, and medical advice specific to your situation.")
        
        return response
    
    def get_medical_guidance(self, query):
        """Provide basic medical guidance based on keywords"""
        guidance_keywords = {
            "asthma": "Always follow your prescribed treatment plan and keep rescue medications accessible.",
            "diabetes": "Monitor blood sugar regularly and maintain a healthy lifestyle as recommended by your healthcare provider.",
            "hypertension": "Regular monitoring and lifestyle modifications are key to managing blood pressure.",
            "fever": "Stay hydrated and rest. Seek medical attention if fever persists or is very high.",
            "headache": "Track triggers and patterns. Persistent headaches should be evaluated by a healthcare provider.",
            "cough": "Stay hydrated and avoid irritants. Persistent coughs need medical evaluation.",
            "pain": "Pain management should always be discussed with healthcare providers.",
            "medication": "Always follow prescribed dosages and discuss any concerns with your healthcare provider.",
            "symptoms": "Keep a record of symptoms to help healthcare providers with accurate assessment.",
            "treatment": "Follow treatment plans as prescribed and communicate regularly with your healthcare team.",
            "diagnosis": "Proper diagnosis requires professional medical evaluation and testing.",
            "prevention": "Prevention strategies should be discussed with healthcare professionals.",
        }
        
        for keyword, advice in guidance_keywords.items():
            if keyword in query:
                return advice
        
        return ""

@app.route('/')
def index():
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Med-Me - Medical Assistant with Book Knowledge</title>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <style>
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                max-width: 900px;
                margin: 0 auto;
                padding: 20px;
                background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
                min-height: 100vh;
            }
            .header {
                text-align: center;
                color: #2c5aa0;
                margin-bottom: 30px;
                background: white;
                padding: 20px;
                border-radius: 15px;
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            }
            .header h1 {
                margin: 0;
                font-size: 2.5em;
                background: linear-gradient(45deg, #2c5aa0, #1e3d6f);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
            }
            .header p {
                margin: 10px 0 0 0;
                color: #666;
                font-size: 1.2em;
            }
            .status {
                text-align: center;
                padding: 10px;
                margin-bottom: 20px;
                border-radius: 10px;
                background-color: #d4edda;
                border: 1px solid #c3e6cb;
                color: #155724;
            }
            .chat-container {
                background: white;
                border-radius: 15px;
                padding: 25px;
                box-shadow: 0 8px 25px rgba(0,0,0,0.1);
                height: 450px;
                overflow-y: auto;
                margin-bottom: 20px;
                border: 1px solid #e0e0e0;
            }
            .message {
                margin: 15px 0;
                padding: 12px 15px;
                border-radius: 10px;
                line-height: 1.4;
            }
            .user-message {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                text-align: right;
                margin-left: 50px;
            }
            .bot-message {
                background-color: #f8f9fa;
                border: 1px solid #e9ecef;
                text-align: left;
                margin-right: 50px;
                white-space: pre-line;
            }
            .input-container {
                display: flex;
                gap: 15px;
                background: white;
                padding: 20px;
                border-radius: 15px;
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            }
            #userInput {
                flex: 1;
                padding: 12px 15px;
                border: 2px solid #e0e0e0;
                border-radius: 25px;
                font-size: 16px;
                outline: none;
                transition: border-color 0.3s;
            }
            #userInput:focus {
                border-color: #2c5aa0;
            }
            #sendBtn {
                padding: 12px 25px;
                background: linear-gradient(135deg, #2c5aa0, #1e3d6f);
                color: white;
                border: none;
                border-radius: 25px;
                cursor: pointer;
                font-size: 16px;
                font-weight: 600;
                transition: transform 0.2s, box-shadow 0.2s;
            }
            #sendBtn:hover {
                transform: translateY(-2px);
                box-shadow: 0 4px 15px rgba(44, 90, 160, 0.3);
            }
            #sendBtn:active {
                transform: translateY(0);
            }
            .disclaimer {
                background: linear-gradient(135deg, #fff3cd, #ffeaa7);
                border: 1px solid #ffeaa7;
                padding: 15px;
                border-radius: 10px;
                margin-top: 20px;
                font-size: 14px;
                text-align: center;
            }
            .loading {
                color: #666;
                font-style: italic;
            }
            
            /* Scrollbar styling */
            .chat-container::-webkit-scrollbar {
                width: 6px;
            }
            .chat-container::-webkit-scrollbar-track {
                background: #f1f1f1;
                border-radius: 10px;
            }
            .chat-container::-webkit-scrollbar-thumb {
                background: #c1c1c1;
                border-radius: 10px;
            }
            .chat-container::-webkit-scrollbar-thumb:hover {
                background: #a8a8a8;
            }
        </style>
    </head>
    <body>
        <div class="header">
            <h1>MED-ME</h1>
            <p>Your AI-Powered Medical Assistant with Book Knowledge</p>
        </div>
        
        <div class="status">
             Connected to medical book database - Ready to answer your questions!
        </div>
        
        <div class="chat-container" id="chatContainer">
            <div class="message bot-message">
                <strong>Med-Me:</strong> Hello! I'm Med-Me, your medical assistant powered by medical book knowledge. I can help answer questions about various medical conditions, treatments, and health topics based on the medical literature in my database. How can I help you today?
            </div>
        </div>
        
        <div class="input-container">
            <input type="text" id="userInput" placeholder="Ask about any medical condition, symptom, or treatment..." onkeypress="handleKeyPress(event)">
            <button id="sendBtn" onclick="sendMessage()">Send</button>
        </div>
        
        <div class="disclaimer">
            <strong> Medical Disclaimer:</strong> This AI assistant provides information from medical literature for educational purposes only. Always consult qualified healthcare professionals for medical advice, diagnosis, and treatment. Never use this information as a substitute for professional medical care.
        </div>

        <script>
            function handleKeyPress(event) {
                if (event.key === 'Enter') {
                    sendMessage();
                }
            }

            function sendMessage() {
                const input = document.getElementById('userInput');
                const message = input.value.trim();
                
                if (message === '') return;
                
                // Add user message to chat
                addMessageToChat('user', message);
                
                // Clear input and show loading
                input.value = '';
                addLoadingMessage();
                
                // Get bot response
                getBotResponse(message);
            }

            function addMessageToChat(sender, message) {
                const chatContainer = document.getElementById('chatContainer');
                const messageDiv = document.createElement('div');
                messageDiv.className = `message ${sender}-message`;
                
                if (sender === 'user') {
                    messageDiv.innerHTML = `<strong>You:</strong> ${message}`;
                } else {
                    messageDiv.innerHTML = `<strong>Med-Me:</strong> ${message}`;
                }
                
                chatContainer.appendChild(messageDiv);
                chatContainer.scrollTop = chatContainer.scrollHeight;
            }
            
            function addLoadingMessage() {
                const chatContainer = document.getElementById('chatContainer');
                const loadingDiv = document.createElement('div');
                loadingDiv.className = 'message bot-message loading';
                loadingDiv.id = 'loading-message';
                loadingDiv.innerHTML = '<strong>Med-Me:</strong>  Searching through medical books...';
                
                chatContainer.appendChild(loadingDiv);
                chatContainer.scrollTop = chatContainer.scrollHeight;
            }
            
            function removeLoadingMessage() {
                const loadingMessage = document.getElementById('loading-message');
                if (loadingMessage) {
                    loadingMessage.remove();
                }
            }

            function getBotResponse(userMessage) {
                fetch('/get_response', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({message: userMessage})
                })
                .then(response => response.json())
                .then(data => {
                    removeLoadingMessage();
                    addMessageToChat('bot', data.response);
                })
                .catch(error => {
                    removeLoadingMessage();
                    console.error('Error:', error);
                    addMessageToChat('bot', 'Sorry, I encountered an error while searching the medical database. Please try again.');
                });
            }
        </script>
    </body>
    </html>
    '''

@app.route('/get_response', methods=['POST'])
def get_response():
    user_message = request.json['message']
    
    if medical_bot and medical_bot.is_loaded:
        response = medical_bot.generate_response(user_message)
    else:
        response = ("The medical database is not available. Please make sure you have:\n"
                   "1. Added your PDF medical books to the 'data/' folder\n"
                   "2. Run 'python create_memory_for_llm.py' to create the database\n"
                   "3. Restarted this Flask app\n\n"
                   "For now, I can only provide basic responses. Please consult healthcare professionals for medical advice.")
    
    return jsonify({'response': response})

def initialize_medical_bot():
    """Initialize the medical bot on startup"""
    global medical_bot
    
    print("\n" + "="*60)
    print(" STARTING MED-ME - MEDICAL ASSISTANT")
    print("="*60)
    
    # Check if database exists
    db_path = "vectorstore/db_faiss"
    if not os.path.exists(db_path):
        print(f"  Vector database not found at {db_path}")
        print(" To set up your medical knowledge base:")
        print("   1. Add your PDF medical books to the 'data/' folder")
        print("   2. Run: python create_memory_for_llm.py")
        print("   3. Restart this Flask app")
        print("\n Starting Flask app without database (basic mode)...")
        medical_bot = None
        return False
    
    # Initialize the medical bot
    try:
        print("Initializing Medical Bot...")
        medical_bot = MedicalBotForFlask(db_path)
        
        if medical_bot.is_loaded:
            print(" Medical Bot initialized successfully!")
            print(f" Database loaded from: {db_path}")
            print(" Ready to answer medical questions from your books!")
            return True
        else:
            print(" Failed to initialize Medical Bot")
            medical_bot = None
            return False
            
    except Exception as e:
        print(f" Error initializing Medical Bot: {e}")
        medical_bot = None
        return False

if __name__ == '__main__':
    # Initialize the medical bot
    bot_initialized = initialize_medical_bot()
    
    print("\n" + "="*60)
    if bot_initialized:
        print(" Med-Me Flask App with Medical Book Knowledge")
    else:
        print(" Med-Me Flask App (Basic Mode)")
    print(" Open your browser and go to: http://localhost:5000")
    print("="*60 + "\n")
    
    app.run(debug=True, port=5000, use_reloader=False)