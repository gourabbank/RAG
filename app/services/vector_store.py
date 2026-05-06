from datetime import datetime, timezone
from functools import lru_cache

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import get_settings
from app.services.embeddings import embed_texts, embed_query
from app.models import SourceChunk


@lru_cache(maxsize=1)
def get_chroma_collection() -> chromadb.Collection:
    settings = get_settings()
    client = chromadb.PersistentClient(
        path=settings.chroma_persist_dir,
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(
        name=settings.chroma_collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def add_chunks(chunks: list[dict]) -> None:
    collection = get_chroma_collection()
    embeddings = embed_texts([c["text"] for c in chunks])

    # Stamp upload time on each chunk's metadata
    now = datetime.now(timezone.utc).isoformat()
    for chunk in chunks:
        chunk["metadata"]["uploaded_at"] = now

    collection.add(
        ids=[c["id"] for c in chunks],
        embeddings=embeddings,
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )


def query_chunks(
    query: str,
    top_k: int,
    document_ids: list[str] | None = None,
) -> list[SourceChunk]:
    collection = get_chroma_collection()
    query_embedding = embed_query(query)

    where_filter = (
        {"document_id": {"$in": document_ids}} if document_ids else None
    )

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )

    sources: list[SourceChunk] = []
    if not results["documents"] or not results["documents"][0]:
        return sources

    for doc, meta, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        sources.append(
            SourceChunk(
                document_id=meta["document_id"],
                filename=meta["filename"],
                content=doc,
                # cosine distance → similarity score
                relevance_score=round(1 - distance, 4),
            )
        )

    return sources


def delete_document(document_id: str) -> int:
    collection = get_chroma_collection()
    existing = collection.get(where={"document_id": document_id})
    if not existing["ids"]:
        return 0
    collection.delete(ids=existing["ids"])
    return len(existing["ids"])


def list_documents() -> list[dict]:
    """Return one record per unique document (document_id + filename + chunk_count)."""
    collection = get_chroma_collection()
    all_items = collection.get(include=["metadatas"])

    seen: dict[str, dict] = {}
    for meta in all_items["metadatas"]:
        doc_id = meta["document_id"]
        if doc_id not in seen:
            seen[doc_id] = {
                "document_id": doc_id,
                "filename": meta["filename"],
                "chunk_count": 0,
                "uploaded_at": meta.get("uploaded_at", ""),
            }
        seen[doc_id]["chunk_count"] += 1

    return list(seen.values())


def get_document_chunk_count(document_id: str) -> int:
    collection = get_chroma_collection()
    result = collection.get(where={"document_id": document_id})
    return len(result["ids"])
