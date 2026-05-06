from pydantic import BaseModel, Field
from typing import Literal
from datetime import datetime


class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    chunk_count: int
    message: str


class DocumentListItem(BaseModel):
    document_id: str
    filename: str
    chunk_count: int
    uploaded_at: str


class DocumentListResponse(BaseModel):
    documents: list[DocumentListItem]
    total: int


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    document_ids: list[str] | None = Field(
        default=None,
        description="Restrict retrieval to specific documents. Omit to search all.",
    )
    conversation_history: list[ChatMessage] = Field(default_factory=list)
    stream: bool = False


class SourceChunk(BaseModel):
    document_id: str
    filename: str
    content: str
    relevance_score: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    model: str
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class DeleteResponse(BaseModel):
    document_id: str
    message: str


class HealthResponse(BaseModel):
    status: str
    version: str
    model: str
    document_count: int
