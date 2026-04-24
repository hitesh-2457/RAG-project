"""Embedding services package."""
from .service import EmbeddingService, get_embedding_service
from .huggingface import HuggingFaceEmbeddingProvider
from .openrouter import OpenRouterEmbeddingProvider

__all__ = [
    'EmbeddingService',
    'get_embedding_service',
    'HuggingFaceEmbeddingProvider',
    'OpenRouterEmbeddingProvider',
]
