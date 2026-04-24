"""Custom exceptions for the RAG application."""
class RAGException(Exception):
    """Base exception for RAG application."""
    pass

class PipelineNotInitializedError(RAGException):
    """Raised when the pipeline is not initialized."""
    pass

class OperationCancelledError(RAGException):
    """Raised when an operation is cancelled by the user."""
    pass

class ConfigurationError(RAGException):
    """Raised when there is a configuration error."""
    pass

class DatabaseConnectionError(RAGException):
    """Raised when there is a database connection error."""
    pass

class EmbeddingGenerationError(RAGException):
    """Raised when there is an error generating embeddings."""
    pass

class DocumentIngestionError(RAGException):
    """Raised when there is an error ingesting documents."""
    pass

class EvaluationError(RAGException):
    """Raised when there is an error during evaluation."""
    pass