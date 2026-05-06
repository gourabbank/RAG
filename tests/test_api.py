"""
Integration tests for the FastAPI endpoints.
Requires a running instance or uses TestClient with mocked services.
"""
import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from app.main import app
from app.models import SourceChunk


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def mock_vector_store():
    """Patch all vector-store calls so tests don't need ChromaDB."""
    with (
        patch("app.routes.documents.add_chunks") as mock_add,
        patch("app.routes.documents.list_documents") as mock_list,
        patch("app.routes.documents.delete_document") as mock_delete,
        patch("app.routes.documents.get_document_chunk_count") as mock_count,
        patch("app.services.vector_store.list_documents") as mock_list_health,
    ):
        mock_list.return_value = []
        mock_list_health.return_value = []
        mock_delete.return_value = 5
        mock_count.return_value = 5
        yield {
            "add": mock_add,
            "list": mock_list,
            "delete": mock_delete,
            "count": mock_count,
        }


@pytest.fixture
def mock_llm():
    with patch("app.routes.chat.generate_answer") as mock_gen, \
         patch("app.routes.chat.query_chunks") as mock_query:
        mock_query.return_value = [
            SourceChunk(
                document_id="doc-123",
                filename="sample.pdf",
                content="Relevant passage from the document.",
                relevance_score=0.92,
            )
        ]
        mock_gen.return_value = "Based on the document, here is the answer."
        yield {"generate": mock_gen, "query": mock_query}


class TestHealth:
    def test_health_returns_ok(self, client, mock_vector_store):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "version" in data
        assert "model" in data


class TestDocumentUpload:
    def test_upload_txt_succeeds(self, client, mock_vector_store):
        content = b"This is a test document with enough content. " * 20
        response = client.post(
            "/api/v1/documents/upload",
            files={"file": ("test.txt", content, "text/plain")},
        )
        assert response.status_code == 201
        data = response.json()
        assert "document_id" in data
        assert data["filename"] == "test.txt"
        assert data["chunk_count"] >= 1

    def test_upload_unsupported_type_returns_415(self, client, mock_vector_store):
        response = client.post(
            "/api/v1/documents/upload",
            files={"file": ("bad.docx", b"data", "application/vnd.openxmlformats")},
        )
        assert response.status_code == 415

    def test_list_documents(self, client, mock_vector_store):
        response = client.get("/api/v1/documents/")
        assert response.status_code == 200
        data = response.json()
        assert "documents" in data
        assert "total" in data

    def test_delete_document(self, client, mock_vector_store):
        response = client.delete("/api/v1/documents/doc-123")
        assert response.status_code == 200
        data = response.json()
        assert data["document_id"] == "doc-123"

    def test_delete_nonexistent_returns_404(self, client, mock_vector_store):
        mock_vector_store["delete"].return_value = 0
        response = client.delete("/api/v1/documents/nonexistent")
        assert response.status_code == 404


class TestChat:
    def test_chat_returns_answer_and_sources(self, client, mock_llm):
        response = client.post(
            "/api/v1/chat/",
            json={"message": "What does the document say?"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "sources" in data
        assert len(data["sources"]) == 1
        assert data["sources"][0]["relevance_score"] == 0.92

    def test_chat_with_document_filter(self, client, mock_llm):
        response = client.post(
            "/api/v1/chat/",
            json={
                "message": "Summarize this.",
                "document_ids": ["doc-123"],
            },
        )
        assert response.status_code == 200
        _, kwargs = mock_llm["query"].call_args
        assert kwargs.get("document_ids") == ["doc-123"] or \
               mock_llm["query"].call_args[0][2] == ["doc-123"]

    def test_chat_empty_message_returns_422(self, client, mock_llm):
        response = client.post("/api/v1/chat/", json={"message": ""})
        assert response.status_code == 422
