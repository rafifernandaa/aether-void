from pydantic import BaseModel
from typing import Optional, List
from enum import Enum


class Difficulty(str, Enum):
    easy = "easy"
    medium = "medium"
    hard = "hard"
    brutal = "brutal"


class IngestResponse(BaseModel):
    doc_id: str
    filename: str
    chunks_extracted: int
    nodes_embedded: int
    status: str


class ForgeRequest(BaseModel):
    doc_ids: List[str]
    difficulty: Difficulty = Difficulty.medium
    count: int = 5
    options_count: int = 5
    topic_focus: Optional[str] = None


class MCQOption(BaseModel):
    key: str
    text: str


class MCQQuestion(BaseModel):
    id: str
    question: str
    options: List[MCQOption]
    correct_key: str
    source_chunk_id: str
    difficulty: Difficulty


class ForgeResponse(BaseModel):
    session_id: str
    questions: List[MCQQuestion]
    total: int
    retrieved_chunks: Optional[List[dict]] = None


class HintRequest(BaseModel):
    session_id: str
    question_id: str
    question_text: str
    doc_ids: List[str]


class HintResponse(BaseModel):
    hint_text: str
    source_filename: str
    source_page: Optional[int]
    source_section: Optional[str]
    chunk_preview: str
    retrieved_chunks: Optional[List[dict]] = None


class AnswerSubmit(BaseModel):
    session_id: str
    question_id: str
    selected_key: str
    correct_key: str
    time_taken_seconds: Optional[int] = None


class SessionResult(BaseModel):
    session_id: str
    score_pct: float
    correct: int
    incorrect: int
    hints_used: int
    xp_earned: int
    credits_earned: int
    strong_topics: List[str]
    weak_topics: List[str]
    evaluation: str


class ChatRequest(BaseModel):
    message: str
    doc_ids: List[str]
    history: Optional[List[dict]] = []
    simulation_context: Optional[dict] = None


class ChatResponse(BaseModel):
    reply: str
    retrieved_chunks: Optional[List[dict]] = None
