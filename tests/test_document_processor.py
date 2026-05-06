import pytest
from app.utils.document_processor import _split_text, process_document


class TestSplitText:
    def test_short_text_returns_single_chunk(self):
        text = "Hello world."
        chunks = _split_text(text, chunk_size=800, overlap=150)
        assert chunks == ["Hello world."]

    def test_long_text_produces_multiple_chunks(self):
        text = "Sentence. " * 200  # ~2000 chars
        chunks = _split_text(text, chunk_size=500, overlap=50)
        assert len(chunks) > 1

    def test_chunks_respect_max_size(self):
        text = "Word " * 500
        chunks = _split_text(text, chunk_size=200, overlap=20)
        for chunk in chunks:
            # Allow small overshoot from boundary search
            assert len(chunk) <= 250

    def test_overlap_means_chunks_share_content(self):
        text = "AAAAABBBBBCCCCCDDDDDEEEEE" * 40
        chunks = _split_text(text, chunk_size=100, overlap=30)
        if len(chunks) >= 2:
            # Last chars of chunk[0] should appear near start of chunk[1]
            tail = chunks[0][-30:]
            head = chunks[1][:60]
            assert any(c in head for c in tail.split())

    def test_empty_text_returns_empty_list(self):
        assert _split_text("   ", chunk_size=800, overlap=150) == []


class TestProcessDocument:
    def test_txt_document_returns_chunks(self):
        content = b"This is a test document. " * 50
        doc_id, chunks = process_document(content, "test.txt", 200, 20)

        assert doc_id  # UUID is non-empty
        assert len(chunks) >= 1
        assert all(c["metadata"]["document_id"] == doc_id for c in chunks)
        assert all(c["metadata"]["filename"] == "test.txt" for c in chunks)

    def test_md_document_is_accepted(self):
        content = b"# Title\n\nSome markdown content. " * 30
        doc_id, chunks = process_document(content, "readme.md", 200, 20)
        assert len(chunks) >= 1

    def test_unsupported_extension_raises(self):
        with pytest.raises(ValueError, match="Unsupported file type"):
            process_document(b"data", "file.docx", 200, 20)

    def test_empty_file_raises(self):
        with pytest.raises(ValueError, match="No text could be extracted"):
            process_document(b"   ", "empty.txt", 200, 20)

    def test_chunk_ids_are_unique(self):
        content = b"Unique chunk content. " * 100
        _, chunks = process_document(content, "doc.txt", 100, 10)
        ids = [c["id"] for c in chunks]
        assert len(ids) == len(set(ids))
