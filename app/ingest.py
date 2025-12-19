from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"

# Embedding model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_documents():
    documents = []

    if not RAW_DATA_DIR.exists():
        raise FileNotFoundError(f"Missing folder: {RAW_DATA_DIR}")

    for file in os.listdir(RAW_DATA_DIR):
        file_path = RAW_DATA_DIR / file

        if file.lower().endswith(".pdf"):
            loader = PyPDFLoader(str(file_path))
            documents.extend(loader.load())

        elif file.lower().endswith(".txt"):
            loader = TextLoader(str(file_path), encoding="utf-8")
            documents.extend(loader.load())

    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )
    return splitter.split_documents(documents)


def create_vector_store(chunks):
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR)
    )

    vectorstore.persist()
    print(f"✅ Vector store created at: {CHROMA_DIR}")


if __name__ == "__main__":
    docs = load_documents()
    print(f"Loaded {len(docs)} documents")

    if len(docs) == 0:
        print("⚠️ No supported docs found in data/raw (add .txt or .pdf).")
        raise SystemExit(1)

    chunks = split_documents(docs)
    print(f"Split into {len(chunks)} chunks")

    create_vector_store(chunks)
