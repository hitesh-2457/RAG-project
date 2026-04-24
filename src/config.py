"""Centralized configuration management for RAG Application."""
import os
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Any, List
from functools import lru_cache


@dataclass
class EmbeddingConfig:
    """Configuration for embedding services."""
    provider: str = "huggingface"
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 32
    cache_enabled: bool = True
    cache_ttl_seconds: int = 3600
    parallel_workers: int = 8  # Number of parallel workers for embedding generation

    @classmethod
    def from_env(cls) -> "EmbeddingConfig":
        """Create config from environment variables."""
        return cls(
            provider=os.getenv("EMBEDDING_PROVIDER", "huggingface"),
            model=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
            batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "32")),
            cache_enabled=os.getenv("EMBEDDING_CACHE_ENABLED", "true").lower() == "true",
            cache_ttl_seconds=int(os.getenv("EMBEDDING_CACHE_TTL", "3600")),
            parallel_workers=int(os.getenv("EMBEDDING_PARALLEL_WORKERS", "8")),
        )


@dataclass
class VectorDBConfig:
    """Configuration for vector database."""
    provider: str = "chroma"
    host: str = "localhost"
    port: int = 8000
    collection_name: str = "documents"
    embedding_dim: Optional[int] = None  # Auto-detected from model
    batch_size: int = 1000
    persistent: bool = True
    path: str = "./data/chroma"

    @classmethod
    def from_env(cls) -> "VectorDBConfig":
        """Create config from environment variables."""
        return cls(
            provider=os.getenv("VECTOR_DB_PROVIDER", "chroma"),
            host=os.getenv("VECTOR_DB_HOST", "localhost"),
            port=int(os.getenv("VECTOR_DB_PORT", "8000")),
            collection_name=os.getenv("VECTOR_DB_COLLECTION", "documents"),
            embedding_dim=int(os.getenv("VECTOR_DB_EMBEDDING_DIM", "0")) or None,
            batch_size=int(os.getenv("VECTOR_DB_BATCH_SIZE", "1000")),
            persistent=os.getenv("VECTOR_DB_PERSISTENT", "true").lower() == "true",
            path=os.getenv("VECTOR_DB_PATH", "./data/chroma"),
        )


@dataclass
class RerankerConfig:
    """Configuration for cross-encoder reranker."""
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    batch_size: int = 16
    device: str = "auto"  # auto, cpu, cuda

    @classmethod
    def from_env(cls) -> "RerankerConfig":
        """Create config from environment variables."""
        return cls(
            model_name=os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
            batch_size=int(os.getenv("RERANKER_BATCH_SIZE", "16")),
            device=os.getenv("RERANKER_DEVICE", "auto"),
        )


@dataclass
class ChunkingConfig:
    """Configuration for document chunking."""
    chunk_size: int = 600
    overlap: int = 100
    chunk_method: str = "recursive"  # recursive, character, token, semantic

    # Semantic chunker specific settings
    similarity_threshold: float = 0.7
    max_sentences_per_chunk: int = 10
    min_sentences_per_chunk: int = 1
    semantic_model_name: str = "all-MiniLM-L6-v2"

    @classmethod
    def from_env(cls) -> "ChunkingConfig":
        """Create config from environment variables."""
        return cls(
            chunk_size=int(os.getenv("CHUNK_SIZE", "600")),
            overlap=int(os.getenv("CHUNK_OVERLAP", "100")),
            chunk_method=os.getenv("CHUNK_METHOD", "semantic"),
            similarity_threshold=float(os.getenv("SEMANTIC_SIMILARITY_THRESHOLD", "0.7")),
            max_sentences_per_chunk=int(os.getenv("SEMANTIC_MAX_SENTENCES", "10")),
            min_sentences_per_chunk=int(os.getenv("SEMANTIC_MIN_SENTENCES", "1")),
            semantic_model_name=os.getenv("SEMANTIC_MODEL_NAME", "all-MiniLM-L6-v2"),
        )


@dataclass
class RetrievalConfig:
    """Configuration for document retrieval."""
    k: int = 10  # Initial retrieval count
    top_k: int = 5  # Final results after reranking
    score_threshold: float = 0.5
    rerank_enabled: bool = True

    @classmethod
    def from_env(cls) -> "RetrievalConfig":
        """Create config from environment variables."""
        return cls(
            k=int(os.getenv("RETRIEVAL_K", "10")),
            top_k=int(os.getenv("RETRIEVAL_TOP_K", "5")),
            score_threshold=float(os.getenv("RETRIEVAL_SCORE_THRESHOLD", "0.5")),
            rerank_enabled=os.getenv("RETRIEVAL_RERANK_ENABLED", "true").lower() == "true",
        )


@dataclass
class ServerConfig:
    """Configuration for Flask server."""
    host: str = "0.0.0.0"
    port: int = 5000
    debug: bool = False
    cors_origins: List[str] = field(default_factory=lambda: ["*"])
    max_content_length: int = 16 * 1024 * 1024  # 16MB
    timeout: int = 30

    @classmethod
    def from_env(cls) -> "ServerConfig":
        """Create config from environment variables."""
        return cls(
            host=os.getenv("SERVER_HOST", "0.0.0.0"),
            port=int(os.getenv("SERVER_PORT", "5000")),
            debug=os.getenv("SERVER_DEBUG", "false").lower() == "true",
            cors_origins=os.getenv("CORS_ORIGINS", "*").split(","),
            max_content_length=int(os.getenv("MAX_CONTENT_LENGTH", str(16 * 1024 * 1024))),
            timeout=int(os.getenv("SERVER_TIMEOUT", "30")),
        )


@dataclass
class LoggingConfig:
    """Configuration for logging."""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file_path: Optional[str] = None
    max_bytes: int = 10 * 1024 * 1024  # 10MB
    backup_count: int = 5

    @classmethod
    def from_env(cls) -> "LoggingConfig":
        """Create config from environment variables."""
        return cls(
            level=os.getenv("LOG_LEVEL", "INFO"),
            format=os.getenv("LOG_FORMAT", "%(asctime)s - %(name)s - %(levelname)s - %(message)s"),
            file_path=os.getenv("LOG_FILE", None),
            max_bytes=int(os.getenv("LOG_MAX_BYTES", str(10 * 1024 * 1024))),
            backup_count=int(os.getenv("LOG_BACKUP_COUNT", "5")),
        )


@dataclass
class LLMConfig:
    """Configuration for LLM services."""
    provider: str = "openai"
    model: str = "gpt-3.5-turbo"
    temperature: float = 0.7
    max_tokens: int = 1000
    api_key: Optional[str] = None
    device: str = "cpu"  # For local models

    @classmethod
    def from_env(cls) -> "LLMConfig":
        """Create config from environment variables."""
        return cls(
            provider=os.getenv("LLM_PROVIDER", "openai"),
            model=os.getenv("LLM_MODEL", "gpt-3.5-turbo"),
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.7")),
            max_tokens=int(os.getenv("LLM_MAX_TOKENS", "1000")),
            api_key=os.getenv("LLM_API_KEY"),
            device=os.getenv("LLM_DEVICE", "cpu"),
        )


@dataclass
class RAGConfig:
    """Main RAG application configuration."""
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    vector_db: VectorDBConfig = field(default_factory=VectorDBConfig)
    reranker: RerankerConfig = field(default_factory=RerankerConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)

    @classmethod
    def from_env(cls) -> "RAGConfig":
        """Create full config from environment variables."""
        return cls(
            embedding=EmbeddingConfig.from_env(),
            vector_db=VectorDBConfig.from_env(),
            reranker=RerankerConfig.from_env(),
            chunking=ChunkingConfig.from_env(),
            retrieval=RetrievalConfig.from_env(),
            server=ServerConfig.from_env(),
            logging=LoggingConfig.from_env(),
            llm=LLMConfig.from_env(),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary for serialization."""
        return asdict(self)


@lru_cache(maxsize=1)
def get_config() -> RAGConfig:
    """Get cached configuration instance (singleton pattern)."""
    return RAGConfig.from_env()


def validate_config(config: RAGConfig) -> bool:
    """Validate configuration values."""
    errors = []

    # Validate embedding config
    if config.embedding.provider not in ["huggingface", "openrouter"]:
        errors.append(f"Invalid embedding provider: {config.embedding.provider}")

    # Validate vector DB config
    if config.vector_db.provider not in ["chroma", "weaviate"]:
        errors.append(f"Invalid vector DB provider: {config.vector_db.provider}")

    # Validate chunking config
    if config.chunking.chunk_size < 50:
        errors.append("Chunk size must be at least 50")
    if config.chunking.overlap >= config.chunking.chunk_size:
        errors.append("Overlap must be less than chunk size")

    # Validate retrieval config
    if config.retrieval.k < 1:
        errors.append("K must be at least 1")
    if config.retrieval.top_k > config.retrieval.k:
        errors.append("Top K cannot exceed K")

    # Validate LLM config
    if config.llm.provider not in ["openai", "anthropic", "huggingface", "openrouter"]:
        errors.append(f"Invalid LLM provider: {config.llm.provider}")
    if config.llm.temperature < 0 or config.llm.temperature > 1:
        errors.append("LLM temperature must be between 0 and 1")
    if config.llm.max_tokens < 1:
        errors.append("LLM max_tokens must be at least 1")

    if errors:
        raise ValueError("Configuration validation failed:\n" + "\n".join(f"  - {e}" for e in errors))

    return True
