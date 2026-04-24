"""Domain services for retrieval and ranking - re-exported from services for backward compatibility."""
# Re-export from services/retrieval to avoid duplication
from src.services.retrieval.vector import VectorRetriever, RetrievedDocument
from src.services.retrieval.rerank import CrossEncoderReranker, RerankedResult

__all__ = [
    'VectorRetriever',
    'RetrievedDocument',
    'CrossEncoderReranker',
    'RerankedResult',
]
