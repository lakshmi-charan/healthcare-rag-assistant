from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from transformers import pipeline


# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"

# Models
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Small, CPU-friendly instruction model for generation
LLM_MODEL = "google/flan-t5-base"


def get_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )
    return vectorstore


def get_llm():
    # Text2text works best with FLAN-T5 models
    gen = pipeline(
        "text2text-generation",
        model=LLM_MODEL,
        max_new_tokens=256,
        do_sample=False,
    )
    return gen


def format_prompt(question: str, contexts: list[str]) -> str:
    joined_context = "\n\n".join(
        [f"[Context {i+1}]\n{c}" for i, c in enumerate(contexts)]
    )

    prompt = f"""
You are a helpful healthcare assistant.
Use ONLY the provided context to answer the question.
If the answer is not in the context, say: "I don't know based on the provided documents."

{joined_context}

Question: {question}

Answer (clear, concise, medically cautious):
""".strip()

    return prompt


def ask(question: str, k: int = 4):
    vectorstore = get_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})

    docs = retriever.get_relevant_documents(question)

    contexts = [d.page_content for d in docs]

    llm = get_llm()
    prompt = format_prompt(question, contexts)

    result = llm(prompt)[0]["generated_text"]

    # Prepare citations (source + snippet)
    sources = []
    for i, d in enumerate(docs, start=1):
        meta = d.metadata or {}
        src = meta.get("source", "unknown")
        page = meta.get("page", None)

        label = f"{src}"
        if page is not None:
            label += f" (page {page})"

        snippet = d.page_content[:250].replace("\n", " ").strip()
        sources.append((i, label, snippet))

    return result, sources


if __name__ == "__main__":
    # Disable Chroma telemetry noise (optional)
    import os
    os.environ["ANONYMIZED_TELEMETRY"] = "False"

    q = "What is hypertension and how is it treated?"
    answer, citations = ask(q, k=3)

    print("\n=== Answer ===\n")
    print(answer)

    print("\n=== Sources ===\n")
    for idx, label, snippet in citations:
        print(f"[{idx}] {label}\n    {snippet}\n")
