import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama

st.set_page_config(page_title="RAG Chatbot")

st.title("📄 Document Based Chatbot")

# Load vector DB
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

llm = Ollama(model="llama3")

# Input user
question = st.text_input("Ask your question:")

if question:
    # 1. Cari dokumen relevan
    docs = vectorstore.similarity_search(question, k=2)

    # 2. Gabungkan konteks
    context = "\n\n".join([doc.page_content for doc in docs])

    # 3. Prompt RAG
    prompt = f"""
    Answer the question using only the context below.
    If the answer is not contained in the context, say “I don’t know.”

    context:
    {context}

    question:
    {question}
    """

    # 4. LLM menjawab
    with st.spinner("🤖 LLM is Thinking..."):
        answer = llm.invoke(prompt)


    st.subheader("Answer:")
    st.write(answer)
