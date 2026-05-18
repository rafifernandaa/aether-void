import os
import uuid
import asyncio
import time
import random
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings
import google.generativeai as genai
from google.api_core import exceptions

# In-memory ChromaDB — persists for app lifetime, sufficient for hackathon demo
_client = chromadb.Client(Settings(anonymized_telemetry=False))
_collection = _client.get_or_create_collection(
    name="aether_knowledge",
    metadata={"hnsw:space": "cosine"},
)

# doc_id → metadata registry
_doc_registry: Dict[str, Dict[str, Any]] = {}


def _get_batch_embeddings(texts: List[str], task_type: str = "retrieval_document") -> List[List[float]]:
    """Embed a list of texts using Google gemini-embedding-2 with retry logic."""
    max_retries = 3
    for attempt in range(max_retries):
        try:
            result = genai.embed_content(
                model="models/gemini-embedding-2",
                content=texts,
                task_type=task_type,
            )
            return result["embedding"]
        except exceptions.ResourceExhausted:
            if attempt == max_retries - 1:
                raise
            # Exponential backoff with jitter
            wait_time = (2 ** attempt) + random.random()
            time.sleep(wait_time)
        except Exception:
            raise


def _get_query_embedding(text: str) -> List[float]:
    """Embed a query (different task type for better retrieval)."""
    embeddings = _get_batch_embeddings([text], task_type="retrieval_query")
    return embeddings[0]


async def ingest_chunks(
    doc_id: str,
    chunks: List[Dict[str, Any]],
) -> int:
    """Embed all chunks and upsert into ChromaDB. Returns count embedded."""
    if not chunks:
        return 0

    loop = asyncio.get_event_loop()

    # Embed in batches of 50 (Gemini supports up to 100 per call, 50 is safer)
    batch_size = 50
    all_ids, all_embeddings, all_documents, all_metadatas = [], [], [], []

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        texts = [c["text"] for c in batch]

        # Run embedding in thread pool (blocking call)
        embeddings = await loop.run_in_executor(
            None,
            lambda t=texts: _get_batch_embeddings(t),
        )

        for chunk, embedding in zip(batch, embeddings):
            all_ids.append(chunk["chunk_id"])
            all_embeddings.append(embedding)
            all_documents.append(chunk["text"])
            all_metadatas.append({
                "doc_id": doc_id,
                "filename": chunk["filename"],
                "page": chunk.get("page") or -1,
                "section": chunk.get("section") or "",
            })

        # Small delay between batches to stay under RPM limits for free tier
        if i + batch_size < len(chunks):
            await asyncio.sleep(2)

    _collection.upsert(
        ids=all_ids,
        embeddings=all_embeddings,
        documents=all_documents,
        metadatas=all_metadatas,
    )

    _doc_registry[doc_id] = {
        "chunk_ids": [c["chunk_id"] for c in chunks],
        "filename": chunks[0]["filename"] if chunks else "",
        "chunk_count": len(chunks),
    }

    return len(chunks)


async def retrieve_relevant(
    query: str,
    doc_ids: List[str],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Retrieve top-k most relevant chunks for a query within given doc_ids."""
    loop = asyncio.get_event_loop()
    query_embedding = await loop.run_in_executor(
        None, lambda: _get_query_embedding(query)
    )

    where_filter = {"doc_id": {"$in": doc_ids}} if doc_ids else None

    results = _collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, _collection.count() or 1),
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )

    output = []
    if results and results["documents"]:
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            output.append({
                "text": doc,
                "filename": meta.get("filename", ""),
                "page": meta.get("page", -1),
                "section": meta.get("section", ""),
                "relevance_score": round(1 - dist, 4),
            })

    return output


def get_doc_info(doc_id: str) -> Optional[Dict[str, Any]]:
    return _doc_registry.get(doc_id)


def list_docs() -> List[Dict[str, Any]]:
    return [
        {"doc_id": k, **v}
        for k, v in _doc_registry.items()
    ]


def count_vectors() -> int:
    return _collection.count()


def purge_all():
    """Clear all documents and vectors from the system."""
    global _doc_registry
    # Delete all items from the collection
    if _collection.count() > 0:
        # Fetch all IDs and delete them
        results = _collection.get()
        if results and results['ids']:
            _collection.delete(ids=results['ids'])
    
    # Clear the registry
    _doc_registry.clear()
