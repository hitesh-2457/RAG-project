"""LLM service facade."""
import os
from typing import Dict, Any, List
from .base import LLMResult
from .openai import OpenAILLMProvider
from .anthropic import AnthropicLLMProvider
from .huggingface import HuggingFaceLLMProvider
from .openrouter import OpenRouterLLMProvider

class LLMService:
    """Main LLM service that manages multiple providers."""

    def __init__(self, provider: str = "openai", config: Dict[str, Any] = None):
        self.provider = provider
        self.config = config or {}
        self._provider_instance = self._create_provider()

    def _create_provider(self):
        """Create the appropriate LLM provider instance."""
        if self.provider == "openai":
            return OpenAILLMProvider(self.config)
        elif self.provider == "anthropic":
            return AnthropicLLMProvider(self.config)
        elif self.provider == "huggingface":
            return HuggingFaceLLMProvider(self.config)
        elif self.provider == "openrouter":
            return OpenRouterLLMProvider(self.config)
        else:
            # Fallback to OpenAI if provider not recognized
            return OpenAILLMProvider(self.config)

    def generate_text(self, prompt: str, **kwargs) -> LLMResult:
        """Generate text from prompt."""
        return self._provider_instance.generate_text(prompt, **kwargs)

    def generate_text_batch(self, prompts: List[str], **kwargs) -> List[LLMResult]:
        """Generate text from multiple prompts."""
        return self._provider_instance.generate_text_batch(prompts, **kwargs)

def get_llm_service():
    """Get the global LLM service instance."""
    provider = os.getenv("LLM_PROVIDER", "openai")
    config = {}

    # Provider-specific config
    if provider == "openai":
        config = {
            "model": os.getenv("OPENAI_MODEL", "gpt-3.5-turbo"),
            "api_key": os.getenv("OPENAI_API_KEY"),
            "temperature": float(os.getenv("OPENAI_TEMPERATURE", "0.7")),
            "max_tokens": int(os.getenv("OPENAI_MAX_TOKENS", "1000"))
        }
    elif provider == "anthropic":
        config = {
            "model": os.getenv("ANTHROPIC_MODEL", "claude-3-haiku-20240307"),
            "api_key": os.getenv("ANTHROPIC_API_KEY"),
            "temperature": float(os.getenv("ANTHROPIC_TEMPERATURE", "0.7")),
            "max_tokens": int(os.getenv("ANTHROPIC_MAX_TOKENS", "1000"))
        }
    elif provider == "openrouter":
        config = {
            "model": os.getenv("OPENROUTER_MODEL", "mistralai/mistral-7b-instruct:free"),
            "api_key": os.getenv("OPENROUTER_API_KEY"),
            "temperature": float(os.getenv("OPENROUTER_TEMPERATURE", "0.7")),
            "max_tokens": int(os.getenv("OPENROUTER_MAX_TOKENS", "1000"))
        }
    elif provider == "huggingface":
        config = {
            "model": os.getenv("HF_LLM_MODEL", "google/flan-t5-base"),
            "device": os.getenv("HF_DEVICE", "cpu")
        }

    return LLMService(provider=provider, config=config)