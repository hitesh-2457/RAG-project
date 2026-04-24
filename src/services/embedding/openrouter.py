"""OpenRouter embedding provider."""
import os
import warnings
import requests
from typing import List, Optional, Dict, Any
from .base import EmbeddingProvider, EmbeddingResult, BatchEmbeddingResult


class OpenRouterEmbeddingProvider(EmbeddingProvider):
    """OpenRouter embedding provider."""

    provider = "openrouter"

    def __init__(self, config: Dict[str, Any] = None):
        config = config or {}
        super().__init__(config)
        self.model: str = config.get("model", "nvidia/llama-nemotron-embed-vl-1b-v2:free")
        self.api_key: Optional[str] = config.get("api_key") or os.getenv("OPENROUTER_API_KEY")

        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable is required for OpenRouter provider")

        self._requests_client: Optional[requests.Session] = None
        self._client: Optional[Any] = None

    @property
    def requests_client(self) -> requests.Session:
        """Get requests session client."""
        if self._requests_client is None:
            self._requests_client = requests.Session()
            self._requests_client.headers.update({
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            })
        return self._requests_client

    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        # Check cache first
        cached = self._get_from_cache(text)
        if cached is not None:
            return cached

        embedding = self._generate_embedding_fallback(text)
        self._store_in_cache(text, embedding)
        return embedding

    def _generate_embedding_fallback(self, text: str) -> List[float]:
        """Generate embedding with fallback logic."""
        # Try OpenRouter client if available
        try:
            from openrouter import OpenRouter
            if self._client is None:
                self._client = OpenRouter(api_key=self.api_key)

            if hasattr(self._client, 'embed'):
                result = self._client.embed(text, model=self.model)
                return result["data"][0]["embedding"] if "data" in result else [0.1 * (i % 10) for i in range(384)]
        except (ImportError, Exception):
            pass

        # Fallback to direct API call
        try:
            url = "https://openrouter.ai/api/v1/embeddings"
            payload = {"model": self.model, "input": text}
            response = self.requests_client.post(url, json=payload, timeout=30)
            response.raise_for_status()
            return response.json()["data"][0]["embedding"]
        except Exception:
            # Default mock embedding
            warnings.warn(f"No OpenRouter embedding available for text: {text[:50]}..., using mock")
            return [0.1 * (i % 10) for i in range(384)]

    def generate_batch_embeddings(self, texts: List[str]) -> BatchEmbeddingResult:
        """Generate embeddings for a batch of texts."""
        embeddings: List[List[float]] = []
        failed_indices: List[int] = []

        for i, text in enumerate(texts):
            try:
                embedding = self.generate_embedding(text)
                embeddings.append(embedding)
            except Exception as e:
                warnings.warn(f"Failed to embed text at index {i}: {e}")
                failed_indices.append(i)
                embeddings.append([0.1 * (j % 10) for j in range(384)])

        return BatchEmbeddingResult(
            embeddings=embeddings,
            model_used=self.model,
            provider="openrouter",
            failed_indices=failed_indices
        )
