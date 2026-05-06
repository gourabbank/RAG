from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import StreamingResponse

from app.config import Settings, get_settings
from app.models import ChatRequest, ChatResponse, SourceChunk
from app.services.vector_store import query_chunks
from app.services.llm import generate_answer, stream_answer

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post("/", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    settings: Settings = Depends(get_settings),
) -> ChatResponse | StreamingResponse:
    sources: list[SourceChunk] = query_chunks(
        query=request.message,
        top_k=settings.retrieval_top_k,
        document_ids=request.document_ids,
    )

    if request.stream:
        async def token_stream():
            async for token in stream_answer(
                request.message, sources, request.conversation_history
            ):
                yield token

        return StreamingResponse(token_stream(), media_type="text/plain")

    answer = generate_answer(
        request.message, sources, request.conversation_history
    )

    return ChatResponse(
        answer=answer,
        sources=sources,
        model=settings.claude_model,
    )
