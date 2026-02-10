# 📄 Document Chatbot (RAG) with LLaMA 3

This project implements a **Retrieval-Augmented Generation (RAG)** chatbot that can answer questions based on the content of multiple PDF documents.  
It uses **FAISS** for vector search, **Ollama** for local LLM inference, and **Streamlit** for the web interface.

---

## 🚀 Features

- Load and process **multiple PDF documents**
- Chunking and embedding using a **lightweight embedding model**
- Fast semantic search with **FAISS**
- Local LLM inference using **LLaMA 3 (via Ollama)**
- Simple and interactive **Streamlit UI**
- Answers are generated **only from document context**

---

## 🧠 Architecture (RAG Flow)

1. PDF documents are stored in `data/`
2. Documents are split into chunks
3. Each chunk is converted into embeddings
4. Embeddings are stored in FAISS index
5. User question → vector similarity search
6. Relevant chunks → LLaMA 3 → final answer

---

## ⚙️ Requirements

- Python 3.9+
- Ollama (installed system-wide)
- Models:
  - `llama3` (LLM)
  - `nomic-embed-text` (embedding)

Install Python dependencies:

- pip install -r requirements.txt
- llama pull llama3
- ollama pull nomic-embed-text


---

## 📥 Ingest PDF Documents
Place all PDF files inside the data/ folder, then run:

python code/ingest.py

---


## 💬 Run the Chatbot
streamlit run code/app.py