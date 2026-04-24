"""Base classes for LLM services."""
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
import hashlib
from datetime import datetime

@dataclass
class LLMResult:
    """Result of LLM generation."""
    text: str
    model_used: str
    provider: str
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "model_used": self.model_used,
            "provider": self.provider,
            "timestamp": self.timestamp,
            "metadata": self.metadata
        }

class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    provider: str = "abstract"

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self._cache: Dict[str, str] = {}

    def _get_cache_key(self, prompt: str) -> str:
        """Generate cache key for prompt."""
        return hashlib.md5(prompt.encode()).hexdigest()

    def _get_from_cache(self, prompt: str) -> Optional[str]:
        """Get result from cache."""
        cache_key = self._get_cache_key(prompt)
        return self._cache.get(cache_key)

    def _store_in_cache(self, prompt: str, result: str) -> None:
        """Store result in cache."""
        cache_key = self._get_cache_key(prompt)
        self._cache[cache_key] = result

    @abstractmethod
    def generate_text(self, prompt: str, **kwargs) -> LLMResult:
        """Generate text from prompt."""
        pass

    @abstractmethod
    def generate_text_batch(self, prompts: List[str], **kwargs) -> List[LLMResult]:
        """Generate text from multiple prompts."""
        pass