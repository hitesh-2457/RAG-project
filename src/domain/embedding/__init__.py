"""Embedding domain entities - re-exported from services for backward compatibility."""
# Re-export from services/embedding/base.py to avoid duplication
from src.services.embedding.base import (
    EmbeddingResult,
    BatchEmbeddingResult,
    EmbeddingProvider,
)

__all__ = [
    'EmbeddingResult',
    'BatchEmbeddingResult',
    'EmbeddingProvider',
]
