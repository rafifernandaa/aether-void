# AETHER // VOID — Neural Learning Agent

AETHER_OS is an enterprise-grade knowledge training agent powered by Gemini 2.0. It allows users to ingest complex documents (PDF, EPUB, TXT, MD), extract key concepts into a vector memory (ChromaDB), and participate in AI-driven evaluation simulations.

## 🚀 Features

- **Knowledge Ingestion**: Upload documents to create "Neural Knowledge Cores."
- **Neural Forge**: Automatically generate multiple-choice questions (MCQs) grounded in your documents.
- **Agent Oracle**: A conversational RAG (Retrieval-Augmented Generation) agent that provides "Memory Anchors" (mnemonics and analogies) to help you retain information.
- **Simulation Arena**: Interactive evaluation mode to test your knowledge with real-time feedback.
- **System Diagnostics**: Monitor vector count, API status, and neural load.
- **Neural Purge**: Securely wipe all ingested data and history.

## 🛠️ Tech Stack

- **Backend**: FastAPI (Python 3.11+)
- **LLM/Embeddings**: Google Gemini 2.0 Flash & Gemini Embedding 2
- **Vector Store**: ChromaDB
- **Frontend**: Vanilla JS / CSS (Cyberpunk/Tactical Aesthetic)
- **Deployment**: Docker / Google Cloud Run

---

## 📁 Directory Structure

```text
aether-os/
├── app/
│   ├── agents/          # AI logic (Ingest, Forge, Oracle, Chat)
│   │   ├── forge_agent.py   # MCQ generation logic
│   │   ├── ingest_agent.py  # Document processing pipeline
│   │   ├── neural_chat.py   # RAG chat agent
│   │   └── oracle_agent.py  # Hint & explanation logic
│   ├── core/            # Shared services & configuration
│   │   ├── chunker.py       # Document parsing and text splitting
│   │   ├── embeddings.py    # Vector store (ChromaDB) & Gemini embeddings
│   │   └── schemas.py       # Pydantic data models
│   ├── static/          # Frontend assets
│   │   └── index.html       # Main UI (Single-page app)
│   └── main.py          # FastAPI application entry point
├── .env.example         # Example environment variables
├── Dockerfile           # Container configuration
├── requirements.txt     # Python dependencies
└── README.md            # This documentation
```

---

## 💻 Local Setup

### Prerequisites
- Python 3.11 or higher
- A [Google AI Studio API Key](https://aistudio.google.com/app/apikey)

### 1. Clone & Install
```bash
git clone <your-repo-url>
cd aether-os
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Environment Variables
Create a `.env` file in the root directory:
```env
GEMINI_API_KEY=your_actual_api_key_here
```

### 3. Run the App
```bash
python -m app.main
```
The app will be available at `http://localhost:8000`.

---

## ☁️ Deployment (Google Cloud Run)

This application is containerized and ready for Google Cloud Run.

### 1. Build the Image
Replace `PROJECT_ID` with your Google Cloud Project ID.
```bash
gcloud builds submit --tag gcr.io/PROJECT_ID/aether-os
```

### 2. Deploy to Cloud Run
```bash
gcloud run deploy aether-os \
  --image gcr.io/PROJECT_ID/aether-os \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --set-env-vars="GEMINI_API_KEY=your_api_key_here"
```

*Note: The default port in the Dockerfile is `8080`, which matches Cloud Run's default.*

---

## 📖 How to Use

1. **Upload**: Go to the **EVALUATION** tab and upload a document (PDF/EPUB/TXT).
2. **Synchronize**: Wait for the "Neural Trace" to stabilize.
3. **Chat**: Use the **Neural Agent** panel to ask questions or get analogies for complex topics.
4. **Forge**: Once documents are loaded, click "Initialize Evaluation Phase" to generate a quiz.
5. **Evaluate**: Answer questions in the **Simulation Arena**.
6. **Purge**: Use the **Settings** (gear icon) to wipe the system memory.

---

## 📜 License
MIT
