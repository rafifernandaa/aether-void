import os
import random
import uvicorn
from dotenv import load_dotenv
load_dotenv(override=True)

import google.generativeai as genai
genai.configure(api_key=os.environ["GEMINI_API_KEY"])

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

from app.core.schemas import (
    ForgeRequest, ForgeResponse,
    HintRequest, HintResponse,
    IngestResponse, ChatRequest, ChatResponse,
)
from app.core.embeddings import list_docs, get_doc_info, count_vectors, purge_all
from app.agents.ingest_agent import run_ingest
from app.agents.forge_agent import run_forge
from app.agents.oracle_agent import run_oracle
from app.agents.neural_chat import run_neural_chat

app = FastAPI(
    title="AETHER_OS",
    description="Enterprise Knowledge Training Agent — Powered by Gemini",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend
app.mount("/static", StaticFiles(directory="app/static"), name="static")


@app.get("/")
async def root():
    return FileResponse("app/static/index.html")


@app.get("/health")
async def health():
    return {"status": "UPLINK_ACTIVE", "version": "1.0.0"}


@app.get("/api/system/status")
async def system_status():
    """Return system health and vector database stats."""
    return {
        "vector_count": count_vectors(),
        "document_count": len(list_docs()),
        "gemini_api": "LINK_ACTIVE" if os.environ.get("GEMINI_API_KEY") else "DISCONNECTED",
        "mock_mode": os.getenv("MOCK_MODE") == "true",
        "uptime": "99.99%",
        "neural_load": f"{random.randint(5, 15)}%",
    }


@app.post("/api/system/purge")
async def system_purge():
    """Wipe all knowledge cores and reset the system."""
    purge_all()
    return {"status": "PURGE_COMPLETE"}


# ── INGEST ──────────────────────────────────────────────────────────────────

@app.post("/api/ingest", response_model=IngestResponse)
async def ingest_document(file: UploadFile = File(...)):
    """Upload a PDF, EPUB, or TXT file for knowledge extraction and embedding."""
    allowed = {".pdf", ".epub", ".txt", ".md"}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {allowed}",
        )

    file_bytes = await file.read()
    if len(file_bytes) > 50 * 1024 * 1024:  # 50MB limit
        raise HTTPException(status_code=413, detail="File too large. Max 50MB.")

    try:
        result = await run_ingest(file_bytes, file.filename)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return result


@app.get("/api/docs")
async def get_docs():
    """List all ingested documents."""
    return {"docs": list_docs()}


@app.get("/api/docs/{doc_id}")
async def get_doc(doc_id: str):
    info = get_doc_info(doc_id)
    if not info:
        raise HTTPException(status_code=404, detail="Document not found.")
    return info


# ── FORGE (MCQ GENERATION) ───────────────────────────────────────────────────

@app.post("/api/forge", response_model=ForgeResponse)
async def forge_questions(request: ForgeRequest):
    """Generate MCQ questions from ingested documents."""
    if not request.doc_ids:
        raise HTTPException(status_code=400, detail="At least one doc_id required.")
    try:
        result = await run_forge(request)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return result


# ── ORACLE (HINTS) ───────────────────────────────────────────────────────────

@app.post("/api/hint", response_model=HintResponse)
async def get_hint(request: HintRequest):
    """Get a non-revealing hint for a specific question, grounded in source material."""
    try:
        result = await run_oracle(request)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return result


# ── NEURAL CHAT ───────────────────────────────────────────────────────────────

@app.post("/api/chat", response_model=ChatResponse)
async def neural_chat(request: ChatRequest):
    """Conversational agent with RAG context from uploaded documents."""
    try:
        response = await run_neural_chat(
            message=request.message,
            doc_ids=request.doc_ids,
            history=request.history or [],
            simulation_context=request.simulation_context,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return response

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
