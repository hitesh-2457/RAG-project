"""Integration tests for RAG pipeline."""
import pytest
from unittest.mock import patch, MagicMock
from src.application.rag_pipeline import RAGPipeline, IngestionResult, QueryResult
from src.domain.retrieval import RetrievedDocument


@pytest.fixture
def pipeline():
    """Create a RAG pipeline for testing with mocked embedding service."""
    config = {
        "vector_db": {
            "provider": "chroma",
            "host": "localhost",
            "port": 8000,
            "collection_name": "test_collection",
            "embedding_dim": 384,
            "batch_size": 100,
            "persistent": False,
            "path": "./data/chroma_test"
        },
        "chunk_size": 100,
        "overlap": 20,
        "embedding_provider": "huggingface",
        "model": "sentence-transformers/all-MiniLM-L6-v2"
    }
    return RAGPipeline(config=config)


class TestRAGPipeline:
    """Tests for RAGPipeline."""

    def test_ingest_documents(self, pipeline):
        """Test document ingestion."""
        docs = pipeline.ingest_documents(["test.txt"], source_type="file")
        assert isinstance(docs, IngestionResult)
        assert len(docs.documents) == 1
        assert len(docs.chunks) > 0
        assert docs.embedding_count > 0

    def test_chunk_documents(self, pipeline):
        """Test document chunking."""
        from src.models import Document
        doc = Document(
            id="doc_1",
            content="This is a test document with enough content to be chunked properly.",
            source="test.txt",
            metadata={}
        )
        chunks = pipeline.chunk_documents([doc])
        assert len(chunks) > 0
        assert all(c.document_id == "doc_1" for c in chunks)

    def test_answer_query(self, pipeline):
        """Test complete query answering pipeline."""
        # First ingest documents to populate the vector database
        pipeline.ingest_documents(["test.txt"])

        # Connect to vector database
        pipeline.vector_db.connect()

        result = pipeline.answer_query(
            query="What is AI?",
            k=5,
            top_k=3
        )
        assert isinstance(result, QueryResult)
        assert result.query == "What is AI?"
        assert len(result.sources) > 0
        assert len(result.scores) > 0
        assert "metadata" in result.__dict__
