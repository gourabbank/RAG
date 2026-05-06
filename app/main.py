from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.models import HealthResponse
from app.routes import chat, documents
from app.services.vector_store import list_documents
from app.services.embeddings import get_embedding_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Eagerly load the embedding model so the first request isn't slow
    get_embedding_model()
    yield


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        description=(
            "A production-ready RAG API — upload documents and ask questions "
            "grounded in their content, powered by Claude and ChromaDB."
        ),
        version=settings.version,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(documents.router, prefix="/api/v1")
    app.include_router(chat.router, prefix="/api/v1")

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health() -> HealthResponse:
        docs = list_documents()
        return HealthResponse(
            status="ok",
            version=settings.version,
            model=settings.claude_model,
            document_count=len(docs),
        )

    return app


app = create_app()
