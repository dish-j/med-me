import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Simple working medical chatbot
class SimpleMedicalBot:
    def __init__(self, db_path="vectorstore/db_faiss"):
        self.db_path = db_path
        self.db = None
        self.embedding_model = None
        self.load_database()
    
    def load_database(self):
        """Load the vector database"""
        try:
            print("Loading embedding model...")
            self.embedding_model = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
            
            print("Loading vector database...")
            self.db = FAISS.load_local(
                self.db_path, 
                self.embedding_model, 
                allow_dangerous_deserialization=True
            )
            print(" Database loaded successfully!")
            
        except Exception as e:
            print(f" Error loading database: {e}")
            return False
        
        return True
    
    def search_documents(self, query, k=3):
        """Search for relevant documents"""
        if not self.db:
            return []
        
        try:
            docs = self.db.similarity_search(query, k=k)
            return docs
        except Exception as e:
            print(f"Error searching documents: {e}")
            return []
    
    def generate_response(self, query, docs):
        """Generate response based on query and documents"""
        if not docs:
            return ("Hello there! I couldn't find specific information about your question in the medical documents. "
                   "Please try rephrasing your question or consult with a healthcare professional.")
        
        # Extract relevant text from documents
        context = "\n".join([doc.page_content[:300] for doc in docs])
        
        # Simple response generation based on keywords
        query_lower = query.lower()
        
        response = "Hello there! Based on the medical documents, here's what I found:\n\n"
        
        # Add context from documents
        if len(context) > 50:
            response += f"Relevant information: {context[:500]}...\n\n"
        
        # Add specific guidance based on common medical terms
        medical_advice = self.get_medical_guidance(query_lower)
        if medical_advice:
            response += medical_advice + "\n\n"
        
        response += ("Please note: This information is for educational purposes only. "
                    "Always consult with qualified healthcare professionals for proper diagnosis and treatment.")
        
        return response
    
    def get_medical_guidance(self, query):
        """Provide basic medical guidance based on keywords"""
        guidance = {
            "asthma": "For asthma management, avoid known triggers, take prescribed medications as directed, and have an inhaler readily available.",
            "diabetes": "Diabetes management typically involves monitoring blood sugar levels, following a healthy diet, regular exercise, and taking medications as prescribed.",
            "hypertension": "High blood pressure can be managed through lifestyle changes like reducing salt intake, regular exercise, maintaining healthy weight, and taking prescribed medications.",
            "fever": "For fever, stay hydrated, rest, and consider over-the-counter fever reducers if recommended by a healthcare provider.",
            "headache": "Headaches may be relieved by rest, hydration, stress management, and avoiding known triggers.",
            "cough": "For persistent cough, stay hydrated, avoid irritants, and consider seeing a healthcare provider if it continues.",
            "pain": "Pain management should be discussed with healthcare providers who can recommend appropriate treatments.",
            "medication": "Always take medications as prescribed and discuss any concerns with your healthcare provider.",
            "symptoms": "Keep track of symptoms and their patterns to help healthcare providers with diagnosis and treatment."
        }
        
        for condition, advice in guidance.items():
            if condition in query:
                return f"General guidance for {condition}: {advice}"
        
        return ""
    
    def chat(self):
        """Main chat interface"""
        print("\n" + "="*60)
        print(" Simple Medical Information Assistant")
        print("Ask me about medical conditions based on your documents.")
        print("Type 'quit', 'exit', or 'q' to stop.")
        print("="*60)
        
        while True:
            try:
                user_query = input("\n What would you like to know? ").strip()
                
                if user_query.lower() in ['quit', 'exit', 'q', '']:
                    print(" Goodbye! Take care of your health!")
                    break
                
                print(" Searching documents...")
                
                # Search for relevant documents
                docs = self.search_documents(user_query)
                
                # Generate response
                response = self.generate_response(user_query, docs)
                
                print("\n" + "="*50)
                print(" Here's what I found:")
                print(response)
                
                if docs:
                    print(f"\n Found {len(docs)} relevant document(s)")
                    
                    show_sources = input("\nWould you like to see the source excerpts? (y/n): ").lower().strip()
                    if show_sources == 'y':
                        for i, doc in enumerate(docs[:2]):
                            print(f"\n--- Source {i+1} ---")
                            print(f"{doc.page_content[:200]}...")
                
                print("="*50)
                
            except KeyboardInterrupt:
                print("\n Goodbye! Take care of your health!")
                break
            except Exception as e:
                print(f"\n Error: {e}")
                print("Please try a different question.")

def main():
    """Main function"""
    print(" Starting Simple Medical Chatbot...")
    
    # Check if database exists
    db_path = "vectorstore/db_faiss"
    if not os.path.exists(db_path):
        print(f" Vector database not found at {db_path}")
        print("Please run create_memory_for_llm.py first to create the database.")
        return
    
    # Create and start the bot
    try:
        bot = SimpleMedicalBot(db_path)
        if bot.db is None:
            print(" Failed to initialize the chatbot.")
            return
        
        bot.chat()
        
    except Exception as e:
        print(f" Error starting chatbot: {e}")

if __name__ == "__main__":
    main()