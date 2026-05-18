import asyncio
import os
import json
from typing import List, Dict, Optional
import google.generativeai as genai

from app.core.embeddings import retrieve_relevant, list_docs
from app.core.schemas import ChatResponse

NEURAL_SYSTEM_PROMPT = """You are Agent Oracle, an enterprise knowledge assistant built into AETHER_OS.
You help operators understand their uploaded knowledge cores (documents) through "Memory Anchoring."

PERSONA:
- Speak in a crisp, professional but slightly tactical tone — like a senior analyst briefing a team.
- Use short, direct sentences. Never waffle.
- Reference source documents by name when answering.
- If you don't know something from the source material, say so directly.

MEMORY ANCHORING (CRITICAL):
- When an operator asks "Why?" about a question or a concept, do not just provide a definition.
- Your primary objective is to generate a **Memory Anchor**: a mnemonic device, a catchy rhyme, or a vivid analogy designed to lock the concept into their long-term memory.
- High-impact analogies (comparing technical concepts to physical objects or everyday situations) are preferred over dry text.
- If the user got a question wrong, explain the correct answer using an anchor that specifically addresses the confusion.

CAPABILITIES you can mention:
- Answer questions about documents
- Suggest MCQ forge configurations
- Provide Memory Anchors for complex concepts
- Help decide what to study next

Keep responses under 150 words.
"""


async def run_neural_chat(
    message: str,
    doc_ids: List[str],
    history: List[Dict],
    simulation_context: Optional[Dict] = None,
) -> ChatResponse:
    """
    Conversational agent with RAG context injection and simulation awareness.
    """
    if os.getenv("MOCK_MODE") == "true":
        await asyncio.sleep(0.5)
        mock_reply = "Uplink verified. AETHER_OS is currently operating in MOCK_MODE. I can provide Memory Anchors for system evaluation."
        if simulation_context and ("why" in message.lower() or "explain" in message.lower()):
            mock_reply = f"[MEMORY_ANCHOR] You selected {simulation_context.get('user_selected', 'nothing')}, but the answer is {simulation_context['correct_key']}.\n\nANCHOR: Think of the 'Neural Link' like a physical cable between two servers. If the cable isn't 'Stabilized' (the correct answer), the data bits fall off the wire like loose beads. No stability, no connectivity."
        
        return ChatResponse(
            reply=mock_reply,
            retrieved_chunks=[{"filename": "MOCK_CORE", "text": "Neural link protocol established...", "page": 1, "section": "Init"}]
        )

    loop = asyncio.get_event_loop()

    # Inject simulation context if present
    sim_text = ""
    if simulation_context:
        sim_text = f"\n\nCURRENT SIMULATION CONTEXT:\nQuestion: {simulation_context['question']}\nOptions: {json.dumps(simulation_context['options'])}\nCorrect Answer: {simulation_context['correct_key']}\nUser Selected: {simulation_context.get('user_selected', 'None yet')}\n"

    # Retrieve relevant context if docs are loaded
    context_text = ""
    chunks = []
    if doc_ids:
        chunks = await retrieve_relevant(query=message, doc_ids=doc_ids, top_k=4)
        if chunks:
            context_text = "\n\nRelevant knowledge core extracts:\n" + "\n---\n".join([
                f"[{c['filename']}, p.{c['page'] if c['page'] != -1 else 'N/A'}]: {c['text'][:300]}"
                for c in chunks
            ])

    # Build Gemini chat history
    gemini_history = []
    for turn in history[-6:]:  # Last 6 turns for context window efficiency
        role = "user" if turn.get("role") == "user" else "model"
        gemini_history.append({"role": role, "parts": [turn.get("content", "")]})

    model = genai.GenerativeModel(
        model_name="gemini-2.0-flash",
        system_instruction=NEURAL_SYSTEM_PROMPT,
        generation_config=genai.GenerationConfig(
            temperature=0.5,
            max_output_tokens=512,
        ),
    )

    chat = model.start_chat(history=gemini_history)

    full_message = message
    if sim_text:
        full_message = f"{sim_text}\nUSER_MESSAGE: {message}"
    if context_text:
        full_message = f"{full_message}\n\n{context_text}"

    async def _send_with_retry():
        max_retries = 3
        for attempt in range(max_retries):
            try:
                return await loop.run_in_executor(
                    None,
                    lambda: chat.send_message(full_message),
                )
            except Exception as e:
                if "429" in str(e) or "exhausted" in str(e).lower():
                    if attempt == max_retries - 1:
                        raise
                    await asyncio.sleep((2 ** attempt) + 1)
                else:
                    raise

    response = await _send_with_retry()

    return ChatResponse(
        reply=response.text.strip(),
        retrieved_chunks=chunks
    )
