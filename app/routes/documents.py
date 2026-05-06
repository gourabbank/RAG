from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from app.config import Settings, get_settings
from app.models import (
    DocumentUploadResponse,
    DocumentListResponse,
    DocumentListItem,
    DeleteResponse,
)
from app.utils.document_processor import process_document
from app.services.vector_store import (
    add_chunks,
    delete_document,
    list_documents,
    get_document_chunk_count,
)

router = APIRouter(prefix="/documents", tags=["Documents"])

MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB


@router.post("/upload", response_model=DocumentUploadResponse, status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
) -> DocumentUploadResponse:
    if file.content_type not in ("application/pdf", "text/plain", "text/markdown"):
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Upload a PDF, TXT, or Markdown file.",
        )

    file_bytes = await file.read()
    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File exceeds the 20 MB limit.")

    try:
        document_id, chunks = process_document(
            file_bytes,
            file.filename or "unknown",
            settings.chunk_size,
            settings.chunk_overlap,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    add_chunks(chunks)

    return DocumentUploadResponse(
        document_id=document_id,
        filename=file.filename or "unknown",
        chunk_count=len(chunks),
        message=f"Successfully indexed {len(chunks)} chunks.",
    )


@router.get("/", response_model=DocumentListResponse)
async def list_all_documents() -> DocumentListResponse:
    docs = list_documents()
    items = [DocumentListItem(**d) for d in docs]
    return DocumentListResponse(documents=items, total=len(items))


@router.delete("/{document_id}", response_model=DeleteResponse)
async def remove_document(document_id: str) -> DeleteResponse:
    deleted = delete_document(document_id)
    if deleted == 0:
        raise HTTPException(
            status_code=404, detail=f"Document '{document_id}' not found."
        )
    return DeleteResponse(
        document_id=document_id,
        message=f"Removed {deleted} chunks from the index.",
    )
