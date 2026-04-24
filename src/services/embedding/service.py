"""Embedding service facade."""
import os
from typing import Dict, Any, List, Callable
from .base import BatchEmbeddingResult
from .huggingface import HuggingFaceEmbeddingProvider
from .openrouter import OpenRouterEmbeddingProvider

class EmbeddingService:
    """Main embedding service that manages multiple providers."""

    def __init__(self, provider: str = "huggingface", config: Dict[str, Any] = None):
        self.provider = provider
        self.config = config or {}
        self._provider_instance = self._create_provider()

    def _create_provider(self):
        """Create the appropriate embedding provider instance."""
        if self.provider == "huggingface":
            return HuggingFaceEmbeddingProvider(self.config)
        elif self.provider == "openrouter":
            return OpenRouterEmbeddingProvider(self.config)
        else:
            raise ValueError(f"Unsupported embedding provider: {self.provider}")

    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        return self._provider_instance.generate_embedding(text)

    def generate_batch_embeddings(self, texts: List[str]) -> BatchEmbeddingResult:
        """Generate embeddings for a batch of texts."""
        return self._provider_instance.generate_batch_embeddings(texts)

    def generate_batch_embeddings_with_progress(self, texts: List[str], progress_callback: Callable = None) -> BatchEmbeddingResult:
        """Generate embeddings for a batch of texts with progress updates."""
        return self._provider_instance.generate_batch_embeddings_with_progress(texts, progress_callback)

    def get_model_info(self) -> Dict[str, str]:
        """Get information about the current embedding model."""
        provider_instance = self._provider_instance
        return {
            "provider": provider_instance.provider,
            "model": getattr(provider_instance, 'model_name',
                           getattr(provider_instance, 'model', 'unknown')),
            "cache_size": len(provider_instance._cache)
        }
def get_embedding_service():
    """Get the global embedding service instance."""
    provider = os.getenv("EMBEDDING_PROVIDER", "huggingface")
    config = {}

    # Provider-specific config
    if provider == "openrouter":
        config = {
            "model": os.getenv("OPENROUTER_EMBEDDING_MODEL",
                             "nvidia/llama-nemotron-embed-vl-1b-v2:free"),
            "api_key": os.getenv("OPENROUTER_API_KEY")
        }
    elif provider == "huggingface":
        config = {
            "model": os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        }

    return EmbeddingService(provider=provider, config=config)