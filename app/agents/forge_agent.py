import uuid
import json
import re
import asyncio
import random
import os
from typing import List
import google.generativeai as genai

from app.core.embeddings import retrieve_relevant
from app.core.schemas import (
    ForgeRequest, ForgeResponse, MCQQuestion, MCQOption, Difficulty
)

DIFFICULTY_INSTRUCTIONS = {
    Difficulty.easy: (
        "Questions should test basic recall and definition-level understanding. "
        "Wrong options should be clearly different from the correct answer."
    ),
    Difficulty.medium: (
        "Questions should test conceptual understanding and application. "
        "Wrong options should be plausible but distinguishable to someone who studied."
    ),
    Difficulty.hard: (
        "Questions should test deep understanding, subtle distinctions, and edge cases. "
        "Wrong options should be highly plausible and require precise knowledge to distinguish."
    ),
    Difficulty.brutal: (
        "Questions should test expert-level mastery. Include nuanced tradeoffs, "
        "exceptions to rules, and multi-step reasoning. Wrong options should be "
        "things experts might plausibly believe without deep mastery."
    ),
}

FORGE_SYSTEM_PROMPT = """You are an expert instructional designer and knowledge assessment specialist.
Your role is to generate rigorous, well-grounded multiple choice questions from provided source material.

CRITICAL RULES:
- Every question MUST be directly answerable from the provided context chunks.
- Never invent facts not present in the source material.
- Each question must have exactly the number of options requested.
- Options must be labeled A, B, C, etc.
- Only ONE option is correct.
- The correct_key field must match exactly one of the option keys.
- Output ONLY valid JSON. No markdown, no explanation, no preamble.
"""

FORGE_USER_TEMPLATE = """Source material chunks:
{chunks}

Generate exactly {count} multiple choice questions at {difficulty} difficulty.
Each question should have exactly {options_count} options.
{topic_focus_instruction}
{difficulty_instruction}

Return a JSON array with this exact structure:
[
  {{
    "question": "Question text here?",
    "options": [
      {{"key": "A", "text": "Option text"}},
      {{"key": "B", "text": "Option text"}},
      ...
    ],
    "correct_key": "C",
    "source_ref": "Brief reference to which chunk this came from"
  }}
]"""


async def run_forge(request: ForgeRequest) -> ForgeResponse:
    """
    Generate MCQ questions grounded in the document chunks.
    """
    if os.getenv("MOCK_MODE") == "true":
        await asyncio.sleep(1) # Simulate network delay
        session_id = str(uuid.uuid4())
        questions = [
            MCQQuestion(
                id=str(uuid.uuid4()),
                question="What is the primary objective of AETHER_OS within this simulation?",
                options=[
                    MCQOption(key="A", text="To generate random data strings"),
                    MCQOption(key="B", text="To facilitate enterprise knowledge training through neural simulation"),
                    MCQOption(key="C", text="To monitor unauthorized network access"),
                    MCQOption(key="D", text="To act as a primary database for user credentials"),
                    MCQOption(key="E", text="To automate hardware maintenance cycles")
                ],
                correct_key="B",
                source_chunk_id="MOCK_DATA",
                difficulty=request.difficulty
            )
        ]
        return ForgeResponse(session_id=session_id, questions=questions, total=len(questions))

    session_id = str(uuid.uuid4())

    # Step 1: Build a broad query to retrieve diverse relevant chunks
    query = request.topic_focus or f"key concepts principles definitions {request.difficulty} level"
    chunks = await retrieve_relevant(
        query=query,
        doc_ids=request.doc_ids,
        top_k=min(request.count * 3, 20),  # Fetch more than needed for variety
    )

    if not chunks:
        raise ValueError("No chunks found for the given documents. Please ingest documents first.")

    # Format chunks for prompt
    chunks_text = "\n\n---\n\n".join([
        f"[Source: {c['filename']}, Page: {c['page'] if c['page'] != -1 else 'N/A'}"
        f"{', Section: ' + c['section'] if c['section'] else ''}]\n{c['text']}"
        for c in chunks
    ])

    topic_instruction = (
        f"Focus specifically on the topic: {request.topic_focus}"
        if request.topic_focus
        else "Cover a diverse range of topics from the source material."
    )

    prompt = FORGE_USER_TEMPLATE.format(
        chunks=chunks_text,
        count=request.count,
        options_count=request.options_count,
        difficulty=request.difficulty.value.upper(),
        topic_focus_instruction=topic_instruction,
        difficulty_instruction=DIFFICULTY_INSTRUCTIONS[request.difficulty],
    )

    # Step 2: Call Gemini
    loop = asyncio.get_event_loop()
    model = genai.GenerativeModel(
        model_name="gemini-2.0-flash",
        system_instruction=FORGE_SYSTEM_PROMPT,
        generation_config=genai.GenerationConfig(
            temperature=0.7,
            max_output_tokens=4096,
        ),
    )

    async def _generate_with_retry():
        max_retries = 3
        for attempt in range(max_retries):
            try:
                return await loop.run_in_executor(
                    None,
                    lambda: model.generate_content(prompt),
                )
            except Exception as e:
                if "429" in str(e) or "exhausted" in str(e).lower():
                    if attempt == max_retries - 1:
                        raise
                    await asyncio.sleep((2 ** attempt) + random.random())
                else:
                    raise

    response = await _generate_with_retry()

    # Step 3: Parse response
    raw = response.text.strip()
    # Strip markdown fences if present
    raw = re.sub(r"^```json\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    try:
        questions_data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Gemini returned invalid JSON: {e}\nRaw: {raw[:500]}")

    # Step 4: Build validated MCQQuestion objects
    questions: List[MCQQuestion] = []
    for i, q in enumerate(questions_data[: request.count]):
        options = [MCQOption(key=o["key"], text=o["text"]) for o in q["options"]]
        questions.append(
            MCQQuestion(
                id=str(uuid.uuid4()),
                question=q["question"],
                options=options,
                correct_key=q["correct_key"],
                source_chunk_id=chunks[i % len(chunks)].get("text", "")[:80],
                difficulty=request.difficulty,
            )
        )

    return ForgeResponse(
        session_id=session_id,
        questions=questions,
        total=len(questions),
        retrieved_chunks=chunks
    )
