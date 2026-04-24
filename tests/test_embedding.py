"""Tests for embedding service."""
import os
import pytest
from src.services.embedding import EmbeddingService, get_embedding_service, HuggingFaceEmbeddingProvider, OpenRouterEmbeddingProvider
from src.services.embedding.service import BatchEmbeddingResult
from src.services.retrieval import RetrievedDocument, VectorRetriever, CrossEncoderReranker


class TestEmbeddingService:
    """Tests for embedding service."""

    def test_service_with_huggingface(self):
        """Test embedding service with HuggingFace provider."""
        service = EmbeddingService(provider="huggingface")

        embedding = service.generate_embedding("Test query")
        assert isinstance(embedding, list)
        assert len(embedding) == 384

        # Check model info
        info = service.get_model_info()
        assert info["provider"] == "huggingface"
        assert "model" in info

    def test_service_with_openrouter(self):
        """Test embedding service with OpenRouter provider."""
        os.environ["OPENROUTER_API_KEY"] = "mock_key"

        service = EmbeddingService(provider="openrouter")

        embedding = service.generate_embedding("Test query")
        assert isinstance(embedding, list)
        assert len(embedding) == 384

        info = service.get_model_info()
        assert info["provider"] == "openrouter"

        del os.environ["OPENROUTER_API_KEY"]

    def test_service_initialization_from_config(self):
        """Test service initialization with full config."""
        config = {
            "embedding_provider": "huggingface",
            "embedding_config": {
                "model": "sentence-transformers/all-MiniLM-L6-v2"
            }
        }
        service = EmbeddingService(
            provider=config["embedding_provider"],
            config=config["embedding_config"]
        )

        embedding = service.generate_embedding("Test")
        assert isinstance(embedding, list)


class TestHuggingFaceEmbeddingProvider:
    """Tests for HuggingFace embedding provider."""

    def test_provider_initialization(self):
        """Test provider initialization with config."""
        config = {"model": "sentence-transformers/all-MiniLM-L6-v2"}
        provider = HuggingFaceEmbeddingProvider(config)
        assert provider.model_name == config["model"]

    def test_generate_embedding_returns_list(self):
        """Test that embedding generation returns a list."""
        provider = HuggingFaceEmbeddingProvider()
        # This will use mock embedding since HF_TOKEN is not set
        text = "This is a test sentence."
        embedding = provider.generate_embedding(text)
        assert isinstance(embedding, list)
        assert len(embedding) == 384  # MiniLM embedding size
        assert all(isinstance(x, (int, float)) for x in embedding)

    def test_batch_embedding(self):
        """Test batch embedding generation."""
        provider = HuggingFaceEmbeddingProvider()
        texts = [
            "First sentence.",
            "Second sentence.",
            "Third sentence."
        ]
        result: BatchEmbeddingResult = provider.generate_batch_embeddings(texts)
        assert isinstance(result, BatchEmbeddingResult)
        assert len(result.embeddings) == len(texts)
        assert len(result.embeddings[0]) == 384
        assert result.model_used == "sentence-transformers/all-MiniLM-L6-v2"
        assert result.provider == "huggingface"

    def test_cache_functionality(self):
        """Test that caching works correctly."""
        provider = HuggingFaceEmbeddingProvider()
        text = "Cached text for testing."

        # First call should generate embedding
        embedding1 = provider.generate_embedding(text)

        # Second call should use cache
        embedding2 = provider.generate_embedding(text)

        # Embeddings should be identical (from cache)
        assert embedding1 == embedding2


class TestOpenRouterEmbeddingProvider:
    """Tests for OpenRouter embedding provider."""

    def test_provider_initialization_without_key_raises_error(self):
        """Test that initialization without API key raises error."""
        # Temporarily set the env var if it exists
        original_key = os.environ.get("OPENROUTER_API_KEY")
        if original_key:
            del os.environ["OPENROUTER_API_KEY"]

        config = {"model": "nvidia/llama-nemotron-embed-vl-1b-v2:free"}
        with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
            OpenRouterEmbeddingProvider(config)

        # Restore original key if it existed
        if original_key:
            os.environ["OPENROUTER_API_KEY"] = original_key

    def test_generate_embedding_returns_list(self):
        """Test that embedding generation returns a list."""
        # Set a mock API key for testing
        os.environ["OPENROUTER_API_KEY"] = "mock_api_key_for_testing"

        config = {"model": "nvidia/llama-nemotron-embed-vl-1b-v2:free"}
        provider = OpenRouterEmbeddingProvider(config)

        # This will use mock embedding since API key is invalid
        text = "This is a test sentence."
        embedding = provider.generate_embedding(text)

        assert isinstance(embedding, list)
        assert len(embedding) == 384
        assert all(isinstance(x, (int, float)) for x in embedding)

        # Clean up
        del os.environ["OPENROUTER_API_KEY"]

    def test_batch_embedding(self):
        """Test batch embedding generation."""
        os.environ["OPENROUTER_API_KEY"] = "mock_api_key_for_testing"

        config = {"model": "nvidia/llama-nemotron-embed-vl-1b-v2:free"}
        provider = OpenRouterEmbeddingProvider(config)

        texts = [
            "First sentence.",
            "Second sentence.",
        ]
        result: BatchEmbeddingResult = provider.generate_batch_embeddings(texts)

        assert isinstance(result, BatchEmbeddingResult)
        assert len(result.embeddings) == len(texts)
        assert len(result.embeddings[0]) == 384
        assert result.provider == "openrouter"

        del os.environ["OPENROUTER_API_KEY"]
