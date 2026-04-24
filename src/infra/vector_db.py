"""Infrastructure layer for vector database operations with dataset support."""
from typing import List, Optional, Dict, Any
from dataclasses import dataclass

import chromadb


@dataclass
class VectorDatabaseConfig:
    """Configuration for vector database connection."""
    provider: str = "chroma"
    host: str = "localhost"
    port: int = 8000
    collection_name: str = "documents"
    embedding_dim: Optional[int] = None  # Dynamic embedding dimension based on model
    batch_size: int = 1000  # Batch size for dataset operations
    persistent: bool = True
    path: str = "./data/chroma"


class VectorDatabase:
    """Abstract interface for vector database operations."""

    def __init__(self, config: VectorDatabaseConfig):
        """
        Initialize the vector database client.

        Args:
            config: Database configuration
        """
        self.config = config
        self.connected = False
        self.embedding_dim = config.embedding_dim or 384  # Default to MiniLM embedding size
        self._client = None
        self._collection = None
        self._connect()

    def _connect(self) -> bool:
        """Connect to the vector database."""
        try:
            import chromadb
            from chromadb.config import Settings

            if self.config.persistent:
                self._client = chromadb.PersistentClient(path=self.config.path)
            else:
                # Use default in-memory client (no remote REST support needed)
                self._client = chromadb.Client()

            self.connected = True
            return True
        except ImportError:
            raise ImportError(
                "ChromaDB is not installed. Install it with: pip install chromadb"
            )
        except Exception as e:
            raise ConnectionError(f"Failed to connect to vector database: {e}")

    def _get_or_create_collection(self) -> Any:
        """Get or create the collection."""
        if not self.connected:
            raise ConnectionError("Not connected to database")
        if self._collection is None:
            self._collection = self._client.get_or_create_collection(
                name=self.config.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
        return self._collection

    def check_and_fix_dimension(self, expected_dim: int) -> bool:
        """
        Check if the collection's embedding dimension matches expected dimension.
        If not, delete and recreate the collection.

        Args:
            expected_dim: Expected embedding dimension

        Returns:
            True if collection exists with correct dimension or was recreated,
            False if collection doesn't exist yet
        """
        if not self.connected:
            raise ConnectionError("Not connected to database")

        try:
            collection = self._client.get_collection(name=self.config.collection_name)
            # Check if embedding dimension matches
            if collection._embedding_function:
                try:
                    actual_dim = collection._embedding_function._embedding_dimension
                    if actual_dim != expected_dim:
                        app_logger = None
                        try:
                            from ..logging_config import get_logger
                            app_logger = get_logger(__name__)
                            app_logger.warning(
                                f"Embedding dimension mismatch: collection has {actual_dim}, "
                                f"expected {expected_dim}. Will recreate collection."
                            )
                        except:
                            pass
                        # Delete and recreate collection
                        self._client.delete_collection(name=self.config.collection_name)
                        self._collection = self._client.create_collection(
                            name=self.config.collection_name,
                            metadata={"hnsw:space": "cosine"}
                        )
                        return True
                except Exception:
                    # Can't determine dimension, proceed with caution
                    pass
            self._collection = collection
            return True
        except Exception:
            # Collection doesn't exist yet
            self._collection = None
            return False

    def connect(self) -> bool:
        """Connect to the vector database."""
        return self._connect()

    def disconnect(self) -> bool:
        """Disconnect from the vector database."""
        self.connected = False
        self._collection = None
        self._client = None
        return True

    def create_collection(self) -> bool:
        """Create or get the collection."""
        if not self.connected:
            raise ConnectionError("Not connected to database")
        self._get_or_create_collection()
        return True

    def add_embeddings(self, embeddings: List[List[float]],
                       documents: List[Dict[str, Any]],
                       ids: Optional[List[str]] = None) -> bool:
        """
        Add document embeddings to the database.

        Args:
            embeddings: List of embedding vectors
            documents: List of document metadata
            ids: Optional list of document IDs

        Returns:
            Success status
        """
        if not self.connected:
            raise ConnectionError("Not connected to database")

        # Validate embedding dimensions
        if embeddings and self.embedding_dim and len(embeddings[0]) != self.embedding_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.embedding_dim}, "
                f"got {len(embeddings[0])}"
            )

        # Generate IDs if not provided
        if ids is None:
            import uuid
            ids = [str(uuid.uuid4()) for _ in range(len(embeddings))]

        # Extract document contents
        contents = [doc.get('content', '') for doc in documents]

        def _flatten_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
            """Flatten metadata to only include ChromaDB-compatible types."""
            result = {}
            for k, v in metadata.items():
                if isinstance(v, (str, int, float, bool, type(None))):
                    result[k] = v
                elif isinstance(v, (list, tuple)):
                    # Convert list/tuple to string representation
                    result[k] = str(list(v))
                elif isinstance(v, dict):
                    # Flatten nested dict by converting to string
                    result[k] = str(v)
                else:
                    # Convert any other type to string
                    result[k] = str(v)
            return result

        try:
            collection = self._get_or_create_collection()
            collection.add(
                embeddings=embeddings,
                documents=contents,
                ids=ids,
                metadatas=[_flatten_metadata({k: v for k, v in doc.items() if k != 'content'}) for doc in documents]
            )
            return True
        except Exception as e:
            app_logger = None
            try:
                from ..logging_config import get_logger
                app_logger = get_logger(__name__)
                app_logger.error(f"Failed to add embeddings: {e}", exc_info=True)
            except:
                pass  # Logging failed, continue
            return False

    def add_dataset_embeddings(self, embeddings: List[List[float]],
                              documents: List[Dict[str, Any]],
                              dataset_split: str,
                              ids: Optional[List[str]] = None) -> bool:
        """
        Add dataset embeddings to the database with split metadata.

        Args:
            embeddings: List of embedding vectors
            documents: List of document metadata
            dataset_split: Name of the dataset split (train/validation/test)
            ids: Optional list of document IDs

        Returns:
            Success status
        """
        if not self.connected:
            raise ConnectionError("Not connected to database")

        # Add dataset split metadata to all documents
        for doc in documents:
            doc['dataset_split'] = dataset_split

        return self.add_embeddings(embeddings, documents, ids)

    def query(self, query_embedding: List[float],
              n_results: int = 10,
              dataset_split: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Query the database for similar embeddings.

        Args:
            query_embedding: Query embedding vector
            n_results: Number of results to return
            dataset_split: Optional filter by dataset split

        Returns:
            List of matching documents with distances
        """
        if not self.connected:
            raise ConnectionError("Not connected to database")

        # Validate query embedding dimension
        if self.embedding_dim and len(query_embedding) != self.embedding_dim:
            raise ValueError(
                f"Query embedding dimension mismatch: expected {self.embedding_dim}, "
                f"got {len(query_embedding)}"
            )

        try:
            collection = self._get_or_create_collection()

            # Build where clause for dataset split filter
            where_clause = None
            if dataset_split:
                where_clause = {"dataset_split": dataset_split}

            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where_clause
            )

            # Process results
            output = []
            # Handle ChromaDB query result format - results['ids'] is a list of lists
            ids = results.get('ids', [])
            distances = results.get('distances', [])
            documents = results.get('documents', [])
            metadatas = results.get('metadatas', [])

            # Get the first batch of results (ids is list of lists)
            if ids and len(ids) > 0:
                id_list = ids[0] if isinstance(ids[0], list) else ids
                distance_list = distances[0] if distances and len(distances) > 0 else []
                doc_list = documents[0] if documents and len(documents) > 0 else []
                metadata_list = metadatas[0] if metadatas and len(metadatas) > 0 else []

                for i, doc_id in enumerate(id_list):
                    output.append({
                        "id": doc_id,
                        "distance": distance_list[i] if i < len(distance_list) else 0.0,
                        "document": {
                            "content": doc_list[i] if i < len(doc_list) else "",
                            "metadata": metadata_list[i] if i < len(metadata_list) else {}
                        }
                    })

            return output
        except Exception as e:
            raise RuntimeError(f"Failed to query database: {e}")


class DatasetOptimizedVectorDB(VectorDatabase):
    """Vector database optimized for dataset operations."""

    def __init__(self, config: VectorDatabaseConfig):
        super().__init__(config)
        self.batch_size = config.batch_size

    def add_dataset_embeddings(self, embeddings: List[List[float]],
                               documents: List[Dict[str, Any]],
                               dataset_split: str) -> bool:
        """Efficiently add dataset embeddings in batches.

        Args:
            embeddings: List of embedding vectors
            documents: List of document metadata
            dataset_split: Name of the dataset split

        Returns:
            Success status
        """
        # Validate embedding dimensions
        if embeddings and self.embedding_dim and len(embeddings[0]) != self.embedding_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.embedding_dim}, "
                f"got {len(embeddings[0])}"
            )

        # Add dataset split metadata to all documents
        for doc in documents:
            doc['dataset_split'] = dataset_split

        # Batch processing for efficiency
        for i in range(0, len(embeddings), self.batch_size):
            batch_embeddings = embeddings[i:i + self.batch_size]
            batch_docs = documents[i:i + self.batch_size]

            if not self.add_embeddings(batch_embeddings, batch_docs):
                return False

        return True