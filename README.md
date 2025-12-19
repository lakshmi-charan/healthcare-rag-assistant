🏥 Healthcare RAG Assistant (LangChain + Hugging Face)

A Retrieval-Augmented Generation (RAG) application for healthcare documents that allows users to upload medical PDFs/TXT files and ask questions grounded strictly in the provided content, with source citations.

The system is fully containerized with Docker and deployed on Hugging Face Spaces using Streamlit.

🔗 Live Demo

👉 Hugging Face Space:
https://huggingface.co/spaces/lakshmi-charan/healthcare-rag-assistant

🚀 Features

📄 Upload healthcare documents (.pdf, .txt)

🔍 Automatic document chunking and embedding

🧠 Semantic retrieval using vector search

🤖 LLM-powered question answering

📌 Source citations for every answer

🎛️ Adjustable Top-K retrieval control

🐳 Dockerized for reproducible deployment

☁️ Hosted on Hugging Face Spaces

🧠 Architecture Overview
User
 │
 │ Upload PDF / TXT
 ▼
Streamlit UI
 │
 │ 1. Load documents
 │ 2. Chunk text
 ▼
Embedding Model (Sentence-Transformers)
 │
 ▼
Chroma Vector Database
 │
 │ Retrieve Top-K relevant chunks
 ▼
LLM (FLAN-T5 via Hugging Face)
 │
 ▼
Grounded Answer + Citations

🛠️ Tech Stack
Component	Technology
UI	Streamlit
RAG Framework	LangChain
Embeddings	sentence-transformers/all-MiniLM-L6-v2
Vector DB	Chroma
LLM	google/flan-t5-base
Backend	Python 3.11
Containerization	Docker
Deployment	Hugging Face Spaces
📂 Project Structure
healthcare-rag-assistant/
│
├── app.py                     # Streamlit entrypoint for HF Spaces
├── Dockerfile                 # Docker configuration
├── requirements.txt           # Python dependencies
├── README.md
│
├── app/
│   ├── ui.py                  # Streamlit UI
│   ├── ingest.py              # Document ingestion pipeline
│   └── rag.py                 # Retrieval + generation logic
│
└── .streamlit/
    └── config.toml            # Streamlit config (file watcher disabled)

⚙️ How It Works (RAG Flow)

Document Ingestion

Uploaded PDFs/TXT files are loaded and split into overlapping chunks.

Embedding

Each chunk is converted into a vector using a Hugging Face sentence-transformer.

Vector Storage

Vectors are stored locally in a Chroma vector database.

Retrieval

On a user query, the system retrieves the Top-K most relevant chunks.

Generation

The retrieved context is injected into a prompt and passed to an LLM.

The model answers only using the retrieved context.

Citations

Source documents and text snippets are shown alongside the answer.

▶️ Run Locally (Without Docker)
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start app
streamlit run app/ui.py

🐳 Run with Docker
# Build image
docker build -t healthcare-rag .

# Run container
docker run -p 8501:8501 healthcare-rag


Open: http://localhost:8501

☁️ Deployment (Hugging Face Spaces)

Space type: Docker

Entry file: app.py

Environment is built from Dockerfile

Models and dependencies are installed during build

This ensures:

No local .venv is shipped

Fully reproducible builds

Production-style deployment

⚠️ Healthcare Disclaimer

This application is for educational and informational purposes only.
It is not a medical device and must not be used for clinical decision-making.
Always consult qualified healthcare professionals for medical advice.

🔮 Future Improvements

Multi-document chat memory

Page-level citation highlighting

PubMed / clinical guideline ingestion

FHIR-structured document support

Model switching (Mistral / Llama / GPT-style APIs)

Role-based access control for enterprise use

👤 Author

Lakshmi Charan

GitHub: https://github.com/lakshmi-charan

Hugging Face: https://huggingface.co/lakshmi-charan

⭐ If you like this project

Give the repo a ⭐ and feel free to fork or extend it!
