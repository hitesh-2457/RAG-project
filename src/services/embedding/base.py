"""Base classes for embedding services."""
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any, Callable
from dataclasses import dataclass, field
import hashlib
from datetime import datetime
@dataclass
class EmbeddingResult:
    """Result of embedding generation."""
    embedding: List[float]
    model_used: str
    provider: str
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "embedding": self.embedding,
            "model_used": self.model_used,
            "provider": self.provider,
            "timestamp": self.timestamp
        }
@dataclass
class BatchEmbeddingResult:
    """Result of batch embedding generation."""
    embeddings: List[List[float]]
    model_used: str
    provider: str
    failed_indices: List[int] = field(default_factory=list)
class EmbeddingProvider(ABC):
    """Abstract base class for embedding providers."""

    provider: str = "abstract"

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self._cache: Dict[str, List[float]] = {}

    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for text."""
        return hashlib.md5(text.encode()).hexdigest()

    def _get_from_cache(self, text: str) -> Optional[List[float]]:
        """Get embedding from cache."""
        cache_key = self._get_cache_key(text)
        return self._cache.get(cache_key)

    def _store_in_cache(self, text: str, embedding: List[float]) -> None:
        """Store embedding in cache."""
        cache_key = self._get_cache_key(text)
        self._cache[cache_key] = embedding

    def generate_batch_embeddings_with_progress(self, texts: List[str], progress_callback: Callable = None) -> BatchEmbeddingResult:
        """Generate embeddings for a batch of texts with progress updates."""
        return self.generate_batch_embeddings(texts)