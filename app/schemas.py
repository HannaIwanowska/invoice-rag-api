from pydantic import BaseModel
from enum import Enum


class DocumentStatus(str, Enum):
    queued = "queued"
    processing = "processing"
    completed = "completed"
    failed = "failed"


class HealthResponse(BaseModel):
    status: str
    app: str


class UploadResponse(BaseModel):
    document_id: str
    status: DocumentStatus
    message: str


class DocumentResponse(BaseModel):
    document_id: str
    filename: str
    status: DocumentStatus
    text: str | None = None
    structured_data: dict | None = None
    error: str | None = None
    indexed: bool = False
    created_at: str
    updated_at: str


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


class SearchResultItem(BaseModel):
    text: str
    metadata: dict
    distance: float


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResultItem]


class IndexResponse(BaseModel):
    document_id: str
    indexed_chunks: int
    message: str


class AnswerRequest(BaseModel):
    question: str
    top_k: int = 5


class AnswerResponse(BaseModel):
    question: str
    answer: str
    sources: list[SearchResultItem]