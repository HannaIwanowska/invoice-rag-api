from fastapi import FastAPI, UploadFile, File, HTTPException, status, BackgroundTasks
from app.processor import process_document
from app.vectorstore import search, index_document
from app.llm import answer_question
from app.schemas import (
    HealthResponse,
    UploadResponse,
    DocumentResponse,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
    IndexResponse,
    AnswerRequest,
    AnswerResponse,
)
from app.storage import store
from pathlib import Path
import uuid


# Configuration
UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


app = FastAPI()

# Endpoints
@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", app="OCR RAG API")


@app.post("/documents/upload", response_model=UploadResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload_file(file: UploadFile = File(...), background_tasks: BackgroundTasks = None):
    extension = Path(file.filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type: {extension}. Allowed types are: {', '.join(ALLOWED_EXTENSIONS)}"
        )
    contents = await file.read()
    document_id = str(uuid.uuid4())
    file_path = UPLOAD_DIR / f"{document_id}{extension}"
    with open(file_path, "wb") as f:
        f.write(contents)
    store.create(document_id, file.filename, str(file_path))

    background_tasks.add_task(process_document, document_id)

    return UploadResponse(document_id=document_id, status="queued", message="File uploaded successfully")


@app.get("/documents/{document_id}", response_model=DocumentResponse)
def get_document(document_id: str):
    doc = store.get(document_id)
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    return DocumentResponse(**doc)


@app.post("/rag/search", response_model=SearchResponse)
def rag_search(request: SearchRequest):
    results = search(request.query, top_k=request.top_k)
    return SearchResponse(
        query=request.query,
        results=[SearchResultItem(**r) for r in results],
    )


@app.post("/documents/{document_id}/index", response_model=IndexResponse)
def index_document_endpoint(document_id: str):
    doc = store.get(document_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} not found",
        )

    chunks = doc.get("chunks")
    if not chunks:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Document {document_id} has no chunks yet. Wait for OCR to finish.",
        )

    count = index_document(document_id, chunks)
    store.update(document_id, indexed=True)

    return IndexResponse(
        document_id=document_id,
        indexed_chunks=count,
        message="Document indexed successfully",
    )


@app.post("/rag/answer", response_model=AnswerResponse)
def rag_answer(request: AnswerRequest):
    result = answer_question(request.question, top_k=request.top_k)
    return AnswerResponse(
        question=request.question,
        answer=result["answer"],
        sources=[SearchResultItem(**r) for r in result["sources"]],
    )