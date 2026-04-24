"""HuggingFace embedding provider."""
import os
import warnings
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional, Dict, Any, Callable, TYPE_CHECKING
from .base import EmbeddingProvider, EmbeddingResult, BatchEmbeddingResult
from ...logging_config import get_logger

if TYPE_CHECKING:
    from huggingface_hub.inference import InferenceClient

try:
    from huggingface_hub.inference import InferenceClient
    HAS_HF_CLIENT = True
except ImportError:
    HAS_HF_CLIENT = False


class HuggingFaceEmbeddingProvider(EmbeddingProvider):
    """HuggingFace embedding provider using sentence-transformers."""

    provider = "huggingface"

    def __init__(self, config: Dict[str, Any] = None):
        config = config or {}
        super().__init__(config)
        self.model_name: str = config.get("model", "sentence-transformers/all-MiniLM-L6-v2")
        self._client: Optional[Any] = None
        self._model: Optional[Any] = None
        self.parallel_workers: int = config.get("parallel_workers", 8)

    def _get_client(self) -> Optional[Any]:
        """Lazy initialization of HuggingFace client."""
        if self._client is None:
            if HAS_HF_CLIENT:
                api_key = os.getenv("HF_TOKEN")
                if api_key:
                    try:
                        self._client = InferenceClient(provider="hf-inference", api_key=api_key)
                    except Exception:
                        warnings.warn("Failed to initialize HF client, using mock embeddings")
                        self._client = None
                else:
                    warnings.warn("HF_TOKEN not set, using mock embedding values")
                    self._client = None
            else:
                warnings.warn("huggingface_hub not installed, using mock embeddings")
                self._client = None
        return self._client

    def _get_model(self) -> Optional[Any]:
        """Lazy initialization of sentence-transformers model."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
            except ImportError:
                warnings.warn("sentence-transformers not installed, using mock embeddings")
                self._model = None
        return self._model

    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        # Check cache first
        cached = self._get_from_cache(text)
        if cached is not None:
            return cached

        embedding = self._generate_embedding_fallback(text)
        self._store_in_cache(text, embedding)
        return embedding

    def generate_batch_embeddings_fast(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a batch of texts using batch encoding (faster)."""
        model = self._get_model()
        if model is not None:
            try:
                # Use batch encoding which is much faster than individual calls
                embeddings = model.encode(texts, show_progress_bar=False).tolist()
                return embeddings
            except Exception as e:
                warnings.warn(f"Batch embedding generation failed: {e}")

        # Fallback to individual embedding generation
        return [self.generate_embedding(text) for text in texts]

    def _generate_embedding_fallback(self, text: str) -> List[float]:
        """Generate embedding with fallback logic and timeout."""
        # Try HuggingFace client
        client = self._get_client()
        if client is not None:
            try:
                if hasattr(client, 'sentence_embedding'):
                    result = client.sentence_embedding(text, model=self.model_name)
                    return result if isinstance(result, list) else list(result)
            except Exception:
                pass  # Fall through to other methods

        # Try sentence-transformers model directly (no nested threading)
        model = self._get_model()
        if model is not None:
            try:
                return model.encode(text).tolist()
            except Exception as e:
                warnings.warn(f"Embedding generation failed for text: {text[:50]}... Error: {e}")

        # Use HTTP client as last resort
        if client is not None and hasattr(client, 'embed'):
            try:
                result = client.embed(text, model=self.model_name)
                return result["data"][0]["embedding"] if "data" in result else [0.1 * (i % 10) for i in range(384)]
            except Exception as e:
                warnings.warn(f"Embedding API call failed for text: {text[:50]}... Error: {e}")

        # Default mock embedding
        warnings.warn(f"No embedding method available for text: {text[:50]}..., using mock")
        return [0.1 * (i % 10) for i in range(384)]

    def generate_batch_embeddings(self, texts: List[str]) -> BatchEmbeddingResult:
        """Generate embeddings for a batch of texts."""
        return self.generate_batch_embeddings_with_progress(texts)

    def _encode_batch(self, texts: List[str]) -> List[List[float]]:
        """Encode a batch of texts using sentence-transformers."""
        from ...logging_config import get_logger
        app_logger = get_logger(__name__)

        model = self._get_model()
        if model is not None:
            try:
                app_logger.info(f"Encoding {len(texts)} texts using sentence-transformers")
                embeddings = model.encode(texts, show_progress_bar=False).tolist()
                app_logger.info(f"Successfully encoded {len(embeddings)} embeddings")
                return embeddings
            except Exception as e:
                app_logger.error(f"Batch encoding failed: {e}", exc_info=True)
                warnings.warn(f"Batch encoding failed: {e}")
        app_logger.info("Falling back to individual embedding generation")
        return [self.generate_embedding(text) for text in texts]

    def generate_batch_embeddings_with_progress(self, texts: List[str], progress_callback: Callable = None) -> BatchEmbeddingResult:
        """Generate embeddings for a batch of texts with progress updates."""
        embeddings: List[List[float]] = []
        failed_indices: List[int] = []
        total = len(texts)

        app_logger = get_logger(__name__)

        # Use sentence-transformers batch encoding for better performance
        # This is much faster than individual encoding
        batch_embeddings = self._encode_batch(texts)

        if len(batch_embeddings) == total:
            # Batch encoding succeeded
            embeddings = batch_embeddings
            app_logger.info(f"Batch encoding succeeded for {total} texts")
            if progress_callback:
                try:
                    progress_callback(100, "embedding", f"Generated embeddings for {total} chunks")
                    app_logger.info(f"Progress callback called with 100% for {total} chunks")
                except Exception as e:
                    app_logger.error(f"Error in progress_callback: {e}", exc_info=True)
        else:
            # Fallback to parallel individual encoding with progress updates
            embeddings = [None] * total

            def encode_single_text(args):
                i, text = args
                try:
                    result = self.generate_embedding(text)
                    if isinstance(result, list):
                        return i, result, None
                    else:
                        return i, [0.1 * (j % 10) for j in range(384)], "invalid result"
                except Exception as e:
                    return i, [0.1 * (j % 10) for j in range(384)], str(e)

            # Process in parallel using ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=self.parallel_workers) as executor:
                results = list(executor.map(encode_single_text, enumerate(texts)))

                for i, result, error in results:
                    if error:
                        failed_indices.append(i)
                        warnings.warn(f"Failed to embed text at index {i}: {error}")
                    embeddings[i] = result

                    # Update progress every 10 texts
                    if progress_callback and (i + 1) % 10 == 0:
                        progress = int((i + 1) / total * 100)
                        try:
                            progress_callback(progress, "embedding", f"Generating embeddings: {i + 1}/{total}")
                        except Exception as e:
                            app_logger.error(f"Error in progress_callback: {e}", exc_info=True)

            # Final progress update
            if progress_callback:
                try:
                    progress_callback(100, "embedding", f"Generated embeddings for {total} chunks (parallel mode)")
                    app_logger.info(f"Final progress callback called for {total} chunks (parallel mode)")
                except Exception as e:
                    app_logger.error(f"Error in final progress_callback: {e}", exc_info=True)

        # Fill any remaining None values with mock embeddings
        for i, emb in enumerate(embeddings):
            if emb is None:
                embeddings[i] = [0.1 * (j % 10) for j in range(384)]
                failed_indices.append(i)

        return BatchEmbeddingResult(
            embeddings=embeddings,
            model_used=self.model_name,
            provider="huggingface",
            failed_indices=failed_indices
        )
