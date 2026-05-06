# DocuMind — RAG Document Intelligence API

A production-ready **Retrieval-Augmented Generation (RAG)** API that lets you upload documents and ask natural-language questions grounded in their content. Built with FastAPI, ChromaDB, sentence-transformers, and Anthropic Claude.

---

## Features

- **Document ingestion** — upload PDF, TXT, or Markdown files via REST; text is chunked, embedded, and stored in ChromaDB
- **Semantic retrieval** — cosine-similarity search using local `all-MiniLM-L6-v2` embeddings (no external embedding API needed)
- **Grounded generation** — Claude claude-sonnet-4-6 answers questions using only retrieved context, with explicit source attribution
- **Streaming support** — token-by-token SSE streaming for real-time UX
- **Conversation history** — multi-turn Q&A with configurable context window
- **Document scoping** — filter retrieval to specific document IDs in a single query
- **Clean REST API** — OpenAPI docs auto-generated at `/docs`

---

## Architecture

```
┌────────────┐     POST /upload      ┌──────────────────┐
│  PDF / TXT │ ──────────────────▶  │  Document Parser  │
└────────────┘                       │  (pypdf / utf-8)  │
                                     └────────┬─────────┘
                                              │ chunks
                                     ┌────────▼─────────┐
                                     │  Embedding Model  │
                                     │ (MiniLM-L6-v2)   │
                                     └────────┬─────────┘
                                              │ vectors
                                     ┌────────▼─────────┐
                                     │    ChromaDB       │
                                     │  (persistent)     │
                                     └──────────────────┘

┌──────────┐    POST /chat    ┌────────────────┐    top-k chunks   ┌───────────┐
│  Client  │ ───────────────▶ │  Query Embed   │ ───────────────▶  │ ChromaDB  │
└──────────┘                  └───────┬────────┘                   └─────┬─────┘
                                      │                                  │
                                      └──────────────────────────────────┘
                                                  │ context
                                         ┌────────▼────────┐
                                         │  Claude claude-sonnet-4-6  │
                                         │  (grounded gen) │
                                         └────────┬────────┘
                                                  │ answer + sources
                                         ┌────────▼────────┐
                                         │    Client       │
                                         └─────────────────┘
```

---

## Quickstart

### 1. Clone and set up

```bash
git clone https://github.com/yourusername/documind.git
cd documind
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Add your Anthropic API key to .env
```

### 3. Run

```bash
uvicorn app.main:app --reload
```

Open **http://localhost:8000/docs** for the interactive API explorer.

---

## API Reference

### Upload a document

```bash
curl -X POST http://localhost:8000/api/v1/documents/upload \
  -F "file=@your_document.pdf"
```

**Response:**
```json
{
  "document_id": "3f7a9c12-...",
  "filename": "your_document.pdf",
  "chunk_count": 42,
  "message": "Successfully indexed 42 chunks."
}
```

### Ask a question

```bash
curl -X POST http://localhost:8000/api/v1/chat/ \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What are the key findings?",
    "document_ids": ["3f7a9c12-..."]
  }'
```

**Response:**
```json
{
  "answer": "The key findings include...",
  "sources": [
    {
      "document_id": "3f7a9c12-...",
      "filename": "your_document.pdf",
      "content": "Relevant passage...",
      "relevance_score": 0.91
    }
  ],
  "model": "claude-sonnet-4-6",
  "created_at": "2025-01-15T10:30:00"
}
```

### Streaming response

```bash
curl -X POST http://localhost:8000/api/v1/chat/ \
  -H "Content-Type: application/json" \
  -d '{"message": "Summarize the document.", "stream": true}'
```

### List / delete documents

```bash
# List all indexed documents
curl http://localhost:8000/api/v1/documents/

# Delete a document
curl -X DELETE http://localhost:8000/api/v1/documents/3f7a9c12-...
```

---

## Configuration

All settings are controlled via environment variables (see `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | **Required.** Your Anthropic API key |
| `CLAUDE_MODEL` | `claude-sonnet-4-6` | Claude model to use |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | sentence-transformers model |
| `CHUNK_SIZE` | `800` | Characters per chunk |
| `CHUNK_OVERLAP` | `150` | Overlap between consecutive chunks |
| `RETRIEVAL_TOP_K` | `5` | Chunks retrieved per query |
| `MAX_CONVERSATION_HISTORY` | `10` | Message turns kept in context |

---

## Running Tests

```bash
pytest -v
```

Tests cover document chunking logic and all API endpoints (with mocked dependencies so no API key is needed).

---

## Project Structure

```
documind/
├── app/
│   ├── main.py               # FastAPI app factory, lifespan, health endpoint
│   ├── config.py             # Pydantic-settings configuration
│   ├── models.py             # Request / response schemas
│   ├── routes/
│   │   ├── chat.py           # POST /api/v1/chat/
│   │   └── documents.py      # POST/GET/DELETE /api/v1/documents/
│   ├── services/
│   │   ├── embeddings.py     # sentence-transformers wrapper
│   │   ├── vector_store.py   # ChromaDB CRUD
│   │   └── llm.py            # Claude generation + streaming
│   └── utils/
│       └── document_processor.py  # PDF/TXT parsing + chunking
├── tests/
│   ├── test_document_processor.py
│   └── test_api.py
├── .env.example
├── requirements.txt
└── pytest.ini
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| API framework | FastAPI + Uvicorn |
| LLM | Anthropic Claude (claude-sonnet-4-6) |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector store | ChromaDB (persistent, local) |
| PDF parsing | pypdf |
| Schema validation | Pydantic v2 |
| Testing | pytest + httpx TestClient |

---

## License

MIT
