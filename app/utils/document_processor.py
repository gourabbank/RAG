import io
import uuid
from pathlib import Path

import pypdf


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping chunks by sentence boundaries where possible."""
    if len(text) <= chunk_size:
        return [text.strip()] if text.strip() else []

    chunks: list[str] = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        if end < len(text):
            # Try to break at a sentence boundary within the last 20% of the chunk
            search_start = start + int(chunk_size * 0.8)
            boundary = -1
            for sep in (".\n", ".\t", ". ", "\n\n", "\n"):
                idx = text.rfind(sep, search_start, end)
                if idx != -1:
                    boundary = idx + len(sep)
                    break
            if boundary != -1:
                end = boundary

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        start = end - overlap

    return chunks


def extract_text_from_pdf(file_bytes: bytes) -> str:
    reader = pypdf.PdfReader(io.BytesIO(file_bytes))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def extract_text_from_txt(file_bytes: bytes) -> str:
    return file_bytes.decode("utf-8", errors="replace")


def process_document(
    file_bytes: bytes,
    filename: str,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[str, list[dict]]:
    """Return (document_id, list of chunk dicts ready for vector store)."""
    ext = Path(filename).suffix.lower()

    if ext == ".pdf":
        raw_text = extract_text_from_pdf(file_bytes)
    elif ext in (".txt", ".md"):
        raw_text = extract_text_from_txt(file_bytes)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Supported: .pdf, .txt, .md")

    if not raw_text.strip():
        raise ValueError("No text could be extracted from the document.")

    document_id = str(uuid.uuid4())
    text_chunks = _split_text(raw_text, chunk_size, chunk_overlap)

    chunks = [
        {
            "id": f"{document_id}_{i}",
            "text": chunk,
            "metadata": {
                "document_id": document_id,
                "filename": filename,
                "chunk_index": i,
            },
        }
        for i, chunk in enumerate(text_chunks)
    ]

    return document_id, chunks
