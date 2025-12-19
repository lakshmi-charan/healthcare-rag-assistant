import os
from pathlib import Path
import streamlit as st

from dotenv import load_dotenv
load_dotenv()

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma

from transformers import pipeline

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"

# Models
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "google/flan-t5-base"


@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


@st.cache_resource
def get_llm():
    return pipeline(
        "text2text-generation",
        model=LLM_MODEL,
        max_new_tokens=256,
        do_sample=False,
    )


def load_docs_from_raw_folder():
    docs = []
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    for file in os.listdir(RAW_DATA_DIR):
        path = RAW_DATA_DIR / file
        if file.lower().endswith(".pdf"):
            docs.extend(PyPDFLoader(str(path)).load())
        elif file.lower().endswith(".txt"):
            docs.extend(TextLoader(str(path), encoding="utf-8").load())
    return docs


def split_docs(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    return splitter.split_documents(docs)


def rebuild_index():
    embeddings = get_embeddings()
    docs = load_docs_from_raw_folder()
    if not docs:
        return 0, 0

    chunks = split_docs(docs)

    # Rebuild persisted store
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
    )
    return len(docs), len(chunks)


def ask_question(question: str, k: int = 4):
    embeddings = get_embeddings()
    llm = get_llm()

    vs = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )
    retriever = vs.as_retriever(search_kwargs={"k": k})

    docs = retriever.get_relevant_documents(question)

    contexts = [d.page_content for d in docs]
    joined = "\n\n".join([f"[Context {i+1}]\n{c}" for i, c in enumerate(contexts)])

    prompt = f"""
You are a helpful healthcare assistant.
Use ONLY the provided context to answer the question.
If the answer is not in the context, say: "I don't know based on the provided documents."

{joined}

Question: {question}

Answer (clear, concise, medically cautious):
""".strip()

    answer = llm(prompt)[0]["generated_text"]

    citations = []
    for i, d in enumerate(docs, start=1):
        meta = d.metadata or {}
        src = meta.get("source", "unknown")
        page = meta.get("page", None)
        label = f"{src}" + (f" (page {page})" if page is not None else "")
        snippet = d.page_content[:220].replace("\n", " ").strip()
        citations.append((i, label, snippet))

    return answer, citations


# ---------------- UI ----------------
st.set_page_config(page_title="Healthcare RAG Assistant", layout="wide")
st.title("🏥 Healthcare RAG Assistant (LangChain + Hugging Face)")

with st.sidebar:
    st.header("📄 Documents")
    st.write("Upload .txt/.pdf → then click **Rebuild Vector Index**")

    uploaded = st.file_uploader("Upload (.txt or .pdf)", type=["txt", "pdf"])
    if uploaded is not None:
        RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        save_path = RAW_DATA_DIR / uploaded.name
        with open(save_path, "wb") as f:
            f.write(uploaded.getbuffer())
        st.success(f"Saved: {uploaded.name}")

    if st.button("Rebuild Vector Index"):
        doc_count, chunk_count = rebuild_index()
        if doc_count == 0:
            st.warning("No documents found in data/raw. Add a .txt or .pdf first.")
        else:
            st.success(f"Indexed {doc_count} docs into {chunk_count} chunks.")

st.divider()

if "chat" not in st.session_state:
    st.session_state.chat = []

st.subheader("💬 Ask a question")
question = st.text_input("Example: What is hypertension and how is it treated?")

col1, col2 = st.columns([1, 3])
with col1:
    k = st.slider("Top-K chunks", 1, 8, 4)
with col2:
    ask_btn = st.button("Ask")

if ask_btn and question.strip():
    answer, citations = ask_question(question.strip(), k=k)
    st.session_state.chat.append((question, answer, citations))

for q, a, cites in reversed(st.session_state.chat):
    st.markdown(f"**You:** {q}")
    st.markdown(f"**Assistant:** {a}")
    with st.expander("Sources / Citations"):
        for idx, label, snippet in cites:
            st.markdown(f"**[{idx}] {label}**")
            st.write(snippet)
    st.divider()
