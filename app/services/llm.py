from typing import AsyncIterator

import anthropic

from app.config import get_settings
from app.models import ChatMessage, SourceChunk

_SYSTEM_PROMPT = """\
You are DocuMind, an expert document analysis assistant.

Answer the user's question using ONLY the context provided below. Follow these rules:
1. Be precise and cite information directly from the context.
2. If the context doesn't contain enough information, say so clearly — never hallucinate.
3. When multiple sources agree, synthesize them. When they conflict, note the discrepancy.
4. Format your answer in clear, readable prose. Use bullet points or numbered lists only when the structure genuinely helps.
5. End complex answers with a brief summary sentence.

Context:
{context}
"""


def _build_context(sources: list[SourceChunk]) -> str:
    if not sources:
        return "No relevant documents found."
    parts = []
    for i, src in enumerate(sources, 1):
        parts.append(
            f"[Source {i} — {src.filename} (relevance: {src.relevance_score})]:\n{src.content}"
        )
    return "\n\n---\n\n".join(parts)


def _build_messages(
    user_message: str,
    history: list[ChatMessage],
    max_history: int,
) -> list[dict]:
    trimmed = history[-(max_history * 2):]
    messages = [{"role": m.role, "content": m.content} for m in trimmed]
    messages.append({"role": "user", "content": user_message})
    return messages


def generate_answer(
    user_message: str,
    sources: list[SourceChunk],
    conversation_history: list[ChatMessage],
) -> str:
    settings = get_settings()
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    system = _SYSTEM_PROMPT.format(context=_build_context(sources))
    messages = _build_messages(
        user_message, conversation_history, settings.max_conversation_history
    )

    response = client.messages.create(
        model=settings.claude_model,
        max_tokens=2048,
        system=system,
        messages=messages,
    )
    return response.content[0].text


async def stream_answer(
    user_message: str,
    sources: list[SourceChunk],
    conversation_history: list[ChatMessage],
) -> AsyncIterator[str]:
    settings = get_settings()
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    system = _SYSTEM_PROMPT.format(context=_build_context(sources))
    messages = _build_messages(
        user_message, conversation_history, settings.max_conversation_history
    )

    with client.messages.stream(
        model=settings.claude_model,
        max_tokens=2048,
        system=system,
        messages=messages,
    ) as stream:
        for text in stream.text_stream:
            yield text
