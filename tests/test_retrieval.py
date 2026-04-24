"""Tests for retrieval domain services."""
import pytest
from src.domain.retrieval import (
    VectorRetriever, CrossEncoderReranker,
    RetrievedDocument, RerankedResult
)


class TestVectorRetriever:
    """Tests for VectorRetriever."""

    def test_retrieve_returns_results(self):
        """Test that retrieve returns documents."""
        retriever = VectorRetriever()
        results = retriever.retrieve("test query", k=5)
        assert isinstance(results, list)
        assert len(results) > 0
        assert all(isinstance(r, RetrievedDocument) for r in results)

    def test_retrieve_has_scores(self):
        """Test that retrieved documents have similarity scores."""
        retriever = VectorRetriever()
        results = retriever.retrieve("test", k=3)
        for result in results:
            assert hasattr(result, 'score')
            assert isinstance(result.score, (int, float))
            assert 0 <= result.score <= 1


class TestCrossEncoderReranker:
    """Tests for CrossEncoderReranker."""

    def test_rerank_returns_results(self):
        """Test that rerank returns documents."""
        reranker = CrossEncoderReranker()
        query = "test query"
        docs = [
            RetrievedDocument(
                document_id=f"doc_{i}",
                content=f"content {i}",
                score=0.5 + i * 0.1,
                metadata={"source": "test"}
            )
            for i in range(3)
        ]
        results = reranker.rerank(query, docs, top_k=2)
        assert isinstance(results, list)
        assert len(results) <= 2
        assert all(isinstance(r, RerankedResult) for r in results)

    def test_rerank_scores_decrease(self):
        """Test that reranked scores are generally decreasing."""
        reranker = CrossEncoderReranker()
        query = "test"
        docs = [
            RetrievedDocument(
                document_id=f"doc_{i}",
                content=f"content {i}",
                score=0.9 - i * 0.1,
                metadata={"source": "test"}
            )
            for i in range(5)
        ]
        results = reranker.rerank(query, docs)
        scores = [r.score for r in results]
        # Scores should be in descending order (or at least not strictly increasing)
        assert scores == sorted(scores, reverse=True)