"""Domain entities for RAG application - core business objects with no external dependencies."""
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime


# ============== Value Objects ==============

@dataclass(frozen=True)
class Embedding:
    """Immutable embedding value object."""
    vector: List[float]
    model: str
    provider: str
    timestamp: datetime = field(default_factory=datetime.utcnow)

    def __post_init__(self):
        if not self.vector:
            raise ValueError("Embedding vector cannot be empty")
        if not self.model:
            raise ValueError("Model name cannot be empty")
        if not self.provider:
            raise ValueError("Provider cannot be empty")


@dataclass(frozen=True)
class Chunk:
    """Immutable text chunk value object."""
    id: str
    content: str
    document_id: str
    start_index: int
    end_index: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.start_index < 0:
            raise ValueError("Start index cannot be negative")
        if self.end_index < self.start_index:
            raise ValueError("End index must be >= start index")

    @property
    def length(self) -> int:
        """Get chunk length."""
        return self.end_index - self.start_index


@dataclass(frozen=True)
class Document:
    """Immutable document value object."""
    id: str
    content: str
    source: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.id:
            raise ValueError("Document ID cannot be empty")
        if not self.source:
            raise ValueError("Source cannot be empty")

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "content": self.content,
            "source": self.source,
            "metadata": self.metadata
        }


@dataclass(frozen=True)
class RetrievedDocument:
    """Immutable retrieved document value object."""
    document_id: str
    content: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    source_file: Optional[str] = None

    def __post_init__(self):
        if not (0.0 <= self.score <= 1.0):
            raise ValueError("Score must be between 0 and 1")

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "document_id": self.document_id,
            "content": self.content,
            "score": self.score,
            "metadata": self.metadata,
            "source_file": self.source_file
        }


@dataclass(frozen=True)
class RerankedResult:
    """Immutable reranked result value object."""
    document_id: str
    content: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    citation_info: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "document_id": self.document_id,
            "content": self.content,
            "score": self.score,
            "metadata": self.metadata,
            "citation_info": self.citation_info
        }


# ============== Domain Models ==============

@dataclass
class DatasetConfig:
    """Configuration for dataset operations."""
    format: str  # 'json', 'parquet', 'csv', 'huggingface'
    cache_dir: str = "./data/cache"
    validation_split: float = 0.1
    test_split: float = 0.2
    shuffle: bool = True
    seed: int = 42
    preprocessing: Dict[str, Any] = None

    def validate(self) -> bool:
        """Validate configuration."""
        if self.format not in ['json', 'parquet', 'csv', 'huggingface']:
            raise ValueError(f"Unsupported format: {self.format}")
        if not (0 <= self.validation_split < 1):
            raise ValueError("validation_split must be between 0 and 1")
        if not (0 <= self.test_split < 1):
            raise ValueError("test_split must be between 0 and 1")
        if self.validation_split + self.test_split >= 1:
            raise ValueError("Sum of splits must be less than 1")
        return True


@dataclass
class VectorDBConfig:
    """Configuration for vector database."""
    provider: str = "chroma"
    host: str = "localhost"
    port: int = 8000
    collection_name: str = "documents"
    embedding_dim: Optional[int] = None
    batch_size: int = 1000
    persistent: bool = True
    path: str = "./data/chroma"

    def validate(self) -> bool:
        """Validate configuration."""
        if self.provider not in ["chroma", "weaviate"]:
            raise ValueError(f"Unsupported provider: {self.provider}")
        if self.batch_size <= 0:
            raise ValueError("Batch size must be positive")
        return True


@dataclass
class ChunkingConfig:
    """Configuration for document chunking."""
    chunk_size: int = 600
    overlap: int = 100
    method: str = "recursive"  # recursive, character, token

    def validate(self) -> bool:
        """Validate configuration."""
        if self.chunk_size < 100:
            raise ValueError("Chunk size must be at least 100")
        if self.overlap >= self.chunk_size:
            raise ValueError("Overlap must be less than chunk size")
        if self.method not in ["recursive", "character", "token"]:
            raise ValueError(f"Unsupported method: {self.method}")
        return True


@dataclass
class RetrievalConfig:
    """Configuration for retrieval operations."""
    k: int = 10
    top_k: int = 5
    score_threshold: float = 0.5
    rerank_enabled: bool = True

    def validate(self) -> bool:
        """Validate configuration."""
        if self.k < 1:
            raise ValueError("K must be at least 1")
        if self.top_k > self.k:
            raise ValueError("Top K cannot exceed K")
        if not (0 <= self.score_threshold <= 1):
            raise ValueError("Score threshold must be between 0 and 1")
        return True
