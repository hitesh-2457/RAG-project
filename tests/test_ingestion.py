"""Tests for ingestion domain services."""
import pytest
from src.domain.ingestion import DocumentIngestor, TextChunker, Document, Chunk


class TestDocumentIngestor:
    """Tests for DocumentIngestor."""

    def test_ingest_returns_document(self):
        """Test that ingest creates a Document."""
        ingestor = DocumentIngestor()
        docs = ingestor.ingest("test.txt", author="test")
        assert len(docs) == 1
        assert isinstance(docs[0], Document)
        assert docs[0].id == "doc_1"
        assert docs[0].source == "test.txt"

    def test_ingest_with_metadata(self):
        """Test that metadata is properly attached."""
        ingestor = DocumentIngestor()
        docs = ingestor.ingest("test.md", author="user", date="2024-01-01")
        assert docs[0].metadata["author"] == "user"
        assert docs[0].metadata["date"] == "2024-01-01"


class TestTextChunker:
    """Tests for TextChunker."""

    def test_chunk_basic(self):
        """Test basic chunking."""
        chunker = TextChunker(chunk_size=10, overlap=2)
        doc = Document(
            id="doc_1",
            content="one two three four five six seven eight nine ten",
            source="test.txt",
            metadata={}
        )
        chunks = chunker.chunk(doc)
        assert len(chunks) > 0
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_chunk_overlap(self):
        """Test that chunks have overlap."""
        chunker = TextChunker(chunk_size=10, overlap=2)
        doc = Document(
            id="doc_1",
            content="a b c d e f g h i j",
            source="test.txt",
            metadata={}
        )
        chunks = chunker.chunk(doc)
        # Check that there's overlap between consecutive chunks
        assert len(chunks) > 1
        # First chunk should end near where second chunk starts
        first_end = chunks[0].end_index
        second_start = chunks[1].start_index
        assert first_end > second_start  # Due to overlap

    def test_chunk_metadata(self):
        """Test that chunk metadata is properly set."""
        chunker = TextChunker(chunk_size=10, overlap=2)
        doc = Document(
            id="doc_1",
            content="word1 word2 word3 word4 word5",
            source="test.txt",
            metadata={"author": "test"}
        )
        chunks = chunker.chunk(doc)
        for chunk in chunks:
            assert chunk.document_id == "doc_1"
            assert "chunk_index" in chunk.metadata
            assert "total_chunks" in chunk.metadata
            assert chunk.metadata["author"] == "test"