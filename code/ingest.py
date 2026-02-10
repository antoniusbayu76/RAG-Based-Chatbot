import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

DATA_PATH = "../data"

all_documents = []

# 1. Load semua PDF di folder data
for file in os.listdir(DATA_PATH):
    if file.lower().endswith(".pdf"):
        pdf_path = os.path.join(DATA_PATH, file)
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()

        # tambahkan metadata sumber
        for doc in documents:
            doc.metadata["source"] = file

        all_documents.extend(documents)

print(f"Total dokumen dimuat: {len(all_documents)}")

# 2. Split text jadi chunk
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
chunks = text_splitter.split_documents(all_documents)

print(f"Total chunk dibuat: {len(chunks)}")

# 3. Embedding
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# 4. Simpan ke FAISS
vectorstore = FAISS.from_documents(chunks, embeddings)
vectorstore.save_local("faiss_index")

print("Semua PDF berhasil diproses dan disimpan")
