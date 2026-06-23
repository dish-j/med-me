# Med-Me 🏥
### RAG-Based Medical Chatbot

A healthcare information platform that uses Retrieval-Augmented Generation (RAG) to provide accurate, document-grounded medical information through a conversational interface.

---

## 🚀 Features
- Intelligent knowledge retrieval from medical documents
- Conversational interface powered by Hugging Face LLMs
- Semantic search using FAISS vector database
- Processes 500+ pages of medical content into 1,200+ searchable records
- Built with LangChain orchestration and Streamlit UI

---

## 🛠️ Tech Stack
| Layer | Technology |
|-------|-----------|
| Orchestration | LangChain |
| Vector Store | FAISS |
| LLM | Hugging Face Models |
| UI | Streamlit |
| Language | Python |

---

## ⚙️ Setup & Installation

1. **Clone the repo**
```bash
git clone https://github.com/dish-j/med-me.git
cd med-me
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Set up environment variables**
```bash
cp .env.example .env
# Add your Hugging Face API token to .env
HUGGINGFACE_API_TOKEN=your_token_here
```

4. **Run the app**
```bash
streamlit run app.py
```

---

## 🧠 Architecture
- Documents are chunked and embedded into FAISS at ingestion
- User queries are embedded and matched semantically
- Top retrieved chunks are injected into the LLM prompt as context
- LangChain manages conversation memory across the session

---

## 📊 Performance
- 500+ pages of medical content ingested
- 1,200+ searchable records indexed
- System tested and validated across 100+ queries

---

## ⚠️ Disclaimer
This chatbot is for informational purposes only and does not constitute medical advice. Always consult a qualified healthcare professional.

---

## 👩‍💻 Author
**Dishita Jain**  
[LinkedIn](https://www.linkedin.com/in/dishita-jain) | [GitHub](https://github.com/dish-j)
