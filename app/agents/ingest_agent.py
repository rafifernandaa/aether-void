import uuid
from app.core.chunker import extract_file
from app.core.embeddings import ingest_chunks
from app.core.schemas import IngestResponse


async def run_ingest(file_bytes: bytes, filename: str) -> IngestResponse:
    """
    Full ingestion pipeline:
    1. Extract text chunks from file
    2. Embed chunks with gemini-embedding-2
    3. Store in ChromaDB
    Returns IngestResponse with doc_id and stats.
    """
    doc_id = str(uuid.uuid4())

    # Step 1: Extract chunks
    chunks = extract_file(file_bytes, filename)

    if not chunks:
        return IngestResponse(
            doc_id=doc_id,
            filename=filename,
            chunks_extracted=0,
            nodes_embedded=0,
            status="EMPTY",
        )

    # Attach doc_id to each chunk
    for chunk in chunks:
        chunk["doc_id"] = doc_id

    # Step 2 & 3: Embed and store
    embedded_count = await ingest_chunks(doc_id, chunks)

    return IngestResponse(
        doc_id=doc_id,
        filename=filename,
        chunks_extracted=len(chunks),
        nodes_embedded=embedded_count,
        status="SYNCED",
    )
