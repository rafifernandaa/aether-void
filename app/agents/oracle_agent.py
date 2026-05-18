import asyncio
import os
import google.generativeai as genai

from app.core.embeddings import retrieve_relevant
from app.core.schemas import HintRequest, HintResponse

ORACLE_SYSTEM_PROMPT = """You are the Oracle, an AI mentor embedded in an enterprise knowledge training system.
Your role is to give hints that GUIDE without GIVING AWAY the answer.

RULES:
- Never state the correct answer directly.
- Point the user toward WHERE in the source material they can find the answer.
- Mention the conceptual territory they should think about.
- Keep hints to 2-3 sentences maximum.
- Always refer to the source material naturally (e.g., "In the section on X..." or "The passage about Y discusses...").
- Be precise about location when page/section info is available.
- Output ONLY the hint text. No labels, no JSON, no markdown.
"""

ORACLE_USER_TEMPLATE = """Question the user is struggling with:
"{question}"

Most relevant source passages:
{chunks}

Write a hint that guides the user toward the answer without revealing it.
Reference the specific source location where the answer can be found."""


async def run_oracle(request: HintRequest) -> HintResponse:
    """
    Generate a grounded hint for a question using RAG.
    """
    if os.getenv("MOCK_MODE") == "true":
        mock_chunks = [
            {
                "filename": "SYSTEM_CORE",
                "text": "AETHER_OS is designed to facilitate enterprise knowledge training through neural simulation by establishing high-fidelity links between the Architect and the dataset.",
                "page": 1,
                "section": "Introduction"
            }
        ]
        return HintResponse(
            hint_text="[MOCK_HINT] Analyze the core definition of AETHER_OS provided in the initialization sequence. Focus on its primary training function.",
            source_filename="SYSTEM_CORE",
            source_page=1,
            source_section="Introduction",
            chunk_preview="AETHER_OS is designed to facilitate enterprise knowledge training through neural simulation...",
            retrieved_chunks=mock_chunks
        )

    # Step 1: Retrieve relevant chunks for this specific question
    chunks = await retrieve_relevant(
        query=request.question_text,
        doc_ids=request.doc_ids,
        top_k=3,
    )

    if not chunks:
        return HintResponse(
            hint_text="The answer can be found in the uploaded knowledge cores. Review the core concepts section.",
            source_filename="N/A",
            source_page=None,
            source_section=None,
            chunk_preview="",
            retrieved_chunks=[]
        )

    # Use the top chunk as primary source reference
    top_chunk = chunks[0]

    chunks_text = "\n\n---\n\n".join([
        f"[{c['filename']}, Page {c['page'] if c['page'] != -1 else 'N/A'}"
        f"{', §' + c['section'] if c['section'] else ''}]\n{c['text']}"
        for c in chunks
    ])

    prompt = ORACLE_USER_TEMPLATE.format(
        question=request.question_text,
        chunks=chunks_text,
    )

    # Step 2: Call Gemini
    loop = asyncio.get_event_loop()
    model = genai.GenerativeModel(
        model_name="gemini-2.0-flash",
        system_instruction=ORACLE_SYSTEM_PROMPT,
        generation_config=genai.GenerationConfig(
            temperature=0.4,
            max_output_tokens=256,
        ),
    )

    response = await loop.run_in_executor(
        None,
        lambda: model.generate_content(prompt),
    )

    hint_text = response.text.strip()

    # Step 3: Build response with source metadata
    return HintResponse(
        hint_text=hint_text,
        source_filename=top_chunk["filename"],
        source_page=top_chunk["page"] if top_chunk["page"] != -1 else None,
        source_section=top_chunk["section"] or None,
        chunk_preview=top_chunk["text"][:120] + "…",
        retrieved_chunks=chunks,
    )
