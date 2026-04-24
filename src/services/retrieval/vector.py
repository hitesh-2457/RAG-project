"""Vector retrieval service."""
from typing import List, Optional
from src.models import RetrievedDocument
from src.infra.vector_db import VectorDatabase, VectorDatabaseConfig


class VectorRetriever:
    """Retrieves documents using vector similarity search."""

    def __init__(self, collection_name: str = "documents"):
        """
        Initialize the vector retriever.

        Args:
            collection_name: Name of the vector collection to query
        """
        self.collection_name: str = collection_name
        self.config = VectorDatabaseConfig(collection_name=collection_name)
        self.db = VectorDatabase(self.config)

    def retrieve(self, query: str, k: int = 10) -> List[RetrievedDocument]:
        """
        Retrieve documents similar to the query.

        Args:
            query: The search query
            k: Number of results to retrieve

        Returns:
            List of retrieved documents with similarity scores
        """
        try:
            # Import embedding model
            from sentence_transformers import SentenceTransformer

            # Generate query embedding
            model = SentenceTransformer('all-MiniLM-L6-v2')
            query_embedding = model.encode([query])[0].tolist()

            # Query the database
            results = self.db.query(
                query_embedding=query_embedding,
                n_results=k
            )

            # Convert results to RetrievedDocument objects
            documents = []
            for result in results:
                doc = result.get('document', {})
                metadata = doc.get('metadata', {})

                # Calculate similarity score from distance (cosine distance -> similarity)
                distance = result.get('distance', 0)
                score = max(0, 1 - distance)  # Convert distance to similarity

                documents.append(
                    RetrievedDocument(
                        document_id=result.get('id', ''),
                        content=doc.get('content', ''),
                        score=score,
                        metadata=metadata,
                        source_file=metadata.get('source_file', metadata.get('source', ''))
                    )
                )

            return documents
        except ImportError:
            raise ImportError(
                "SentenceTransformers is not installed. "
                "Install it with: pip install sentence-transformers"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to retrieve documents: {e}")

    def close(self):
        """Close the database connection."""
        self.db.disconnect()
