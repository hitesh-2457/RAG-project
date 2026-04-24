"""Reranking service."""
from typing import List, Optional, Dict, Any
from src.models import RerankedResult, RetrievedDocument


class CrossEncoderReranker:
    """Reranks retrieved documents using cross-encoder models."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """
        Initialize the cross-encoder reranker.

        Args:
            model_name: Name of the cross-encoder model to use
        """
        self.model_name: str = model_name
        self._model = None
        self._model_loaded = False

    def _get_model(self):
        """Load the cross-encoder model (lazy loading)."""
        if not self._model_loaded:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self.model_name)
                self._model_loaded = True
            except ImportError:
                # Fallback: use simple scoring if model not available
                self._model = None
                self._model_loaded = True
        return self._model

    def rerank(self, query: str, documents: List[RetrievedDocument],
               top_k: Optional[int] = None) -> List[RerankedResult]:
        """
        Rerank documents based on relevance to the query.

        Args:
            query: The original search query
            documents: Documents to rerank
            top_k: Number of top results to return (defaults to all)

        Returns:
            List of reranked documents with updated scores
        """
        model = self._get_model()

        if model is not None and self._model_loaded:
            # Use actual cross-encoder for reranking
            try:
                pairs = [(query, doc.content) for doc in documents]
                scores = model.predict(pairs)

                # Create reranked results with actual scores
                reranked = []
                for i, doc in enumerate(documents):
                    adjusted_score = float(scores[i]) if i < len(scores) else doc.score
                    reranked.append(RerankedResult(
                        document_id=doc.document_id,
                        content=doc.content,
                        score=adjusted_score,
                        metadata=doc.metadata,
                        citation_info=self._extract_citation_info(doc)
                    ))

                # Sort by score descending
                reranked.sort(key=lambda x: x.score, reverse=True)

                if top_k:
                    reranked = reranked[:top_k]

                return reranked
            except Exception:
                # Fallback to simple scoring if model fails
                return self._rerank_fallback(query, documents, top_k)
        else:
            # Fallback: use simple scoring
            return self._rerank_fallback(query, documents, top_k)

    def _rerank_fallback(self, query: str, documents: List[RetrievedDocument],
                         top_k: Optional[int] = None) -> List[RerankedResult]:
        """Fallback reranking when cross-encoder is not available."""
        query_lower = query.lower()
        reranked: List[RerankedResult] = []

        for doc in documents:
            # Simple keyword-based scoring
            content_lower = doc.content.lower()
            score = doc.score

            # Boost score for keyword matches
            query_words = query_lower.split()
            matches = sum(1 for word in query_words if word in content_lower)
            if query_words:
                keyword_score = matches / len(query_words)
                score = score * 0.5 + keyword_score * 0.5

            reranked.append(RerankedResult(
                document_id=doc.document_id,
                content=doc.content,
                score=score,
                metadata=doc.metadata,
                citation_info=self._extract_citation_info(doc)
            ))

        # Sort by score descending
        reranked.sort(key=lambda x: x.score, reverse=True)

        if top_k:
            reranked = reranked[:top_k]

        return reranked

    def _extract_citation_info(self, doc: RetrievedDocument) -> Dict[str, Any]:
        """Extract citation information from a document."""
        return {
            "source": doc.metadata.get("source_file", "unknown"),
            "relevance": doc.score,
            "sections": self._identify_sections(doc.content)
        }

    def _identify_sections(self, content: str) -> List[str]:
        """Identify relevant sections in the content."""
        # Simple keyword-based section identification
        sections: List[str] = []
        keywords: List[str] = ["method", "result", "conclusion", "introduction", "background"]
        for keyword in keywords:
            if keyword.lower() in content.lower():
                sections.append(keyword)
        return sections if sections else ["general"]
