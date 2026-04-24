"""Main RAG pipeline orchestrating the full retrieval-augmented generation flow."""
from typing import List, Optional, Dict, Any, Callable
from dataclasses import dataclass
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..config import RAGConfig, get_config
from ..logging_config import get_logger


class CancelledError(Exception):
    """Exception raised when an operation is cancelled."""
    pass

logger = get_logger(__name__)
app_logger = logger  # Alias for compatibility


def _update_progress(progress_id: str, stage: str, message: str, progress: int, metadata: Dict = None):
    """Helper to update progress via the progress manager."""
    from ..infra.progress_manager import progress_manager
    progress_manager.update_progress(
        progress_id,
        stage=stage,
        message=message,
        progress=progress,
        metadata=metadata or {}
    )
from ..services.embedding.service import EmbeddingService, BatchEmbeddingResult
from ..services.retrieval.vector import VectorRetriever
from ..services.retrieval.rerank import CrossEncoderReranker
from ..services.dataset.loader import DatasetService
from ..domain.ingestion import DocumentIngestor, TextChunker
from ..domain.semantic_chunker import SemanticChunker
from ..domain.evaluation import RAGSEvaluator
from ..infra.vector_db import VectorDatabase, VectorDatabaseConfig
from ..domain.retrieval import RetrievedDocument, RerankedResult
from ..models import Document, Chunk
from ..services.llm.service import get_llm_service


@dataclass
class QueryResult:
    """Result of a RAG query."""
    query: str
    answer: str
    sources: List[Dict[str, Any]]
    scores: List[float]
    metadata: Dict[str, Any]


@dataclass
class IngestionResult:
    """Result of document ingestion."""
    documents: List[Document]
    chunks: List[Chunk]
    embeddings: List[List[float]]
    embedding_count: int


class RAGPipeline:
    """Complete RAG pipeline with embedding support."""

    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize the RAG pipeline.

        Args:
            config: Pipeline configuration dictionary (optional, uses env if not provided)
        """
        # Load config from env if not provided
        if config is None:
            config = {}

        # Merge provided config with environment config
        self.config = config
        self.env_config = get_config()

        # Handle nested vector_db config
        vector_db_config = config.get("vector_db", {})
        if isinstance(vector_db_config, dict):
            # Merge nested vector_db config with top-level keys
            for key in ["provider", "host", "port", "collection_name", "embedding_dim", "batch_size", "persistent", "path"]:
                if key not in config:
                    config[key] = vector_db_config.get(key)
                elif key in vector_db_config:
                    # Top-level key takes precedence
                    pass

        # Initialize components
        self.ingestor = DocumentIngestor()

        # Initialize chunker based on configuration
        chunk_method = config.get("chunk_method", self.env_config.chunking.chunk_method)
        if chunk_method == "semantic":
            self.chunker = SemanticChunker(
                chunk_size=config.get("chunk_size", self.env_config.chunking.chunk_size),
                overlap=config.get("overlap", self.env_config.chunking.overlap),
                similarity_threshold=config.get("similarity_threshold", self.env_config.chunking.similarity_threshold),
                max_sentences_per_chunk=config.get("max_sentences_per_chunk", self.env_config.chunking.max_sentences_per_chunk),
                min_sentences_per_chunk=config.get("min_sentences_per_chunk", self.env_config.chunking.min_sentences_per_chunk),
                model_name=config.get("semantic_model_name", self.env_config.chunking.semantic_model_name)
            )
        else:
            # Default to recursive/character-based chunking
            self.chunker = TextChunker(
                chunk_size=config.get("chunk_size", self.env_config.chunking.chunk_size),
                overlap=config.get("overlap", self.env_config.chunking.overlap)
            )
        self.vector_db = VectorDatabase(VectorDatabaseConfig(
            provider=config.get("provider", self.env_config.vector_db.provider),
            host=config.get("host", self.env_config.vector_db.host),
            port=config.get("port", self.env_config.vector_db.port),
            collection_name=config.get("collection_name", self.env_config.vector_db.collection_name),
            embedding_dim=config.get("embedding_dim", self.env_config.vector_db.embedding_dim),
            batch_size=config.get("batch_size", self.env_config.vector_db.batch_size),
            persistent=config.get("persistent", self.env_config.vector_db.persistent),
            path=config.get("path", self.env_config.vector_db.path),
        ))
        self.retriever = VectorRetriever(
            collection_name=config.get("collection_name", self.env_config.vector_db.collection_name)
        )
        self.reranker = CrossEncoderReranker(
            model_name=config.get("reranker_model", self.env_config.reranker.model_name)
        )
        self.evaluator = RAGSEvaluator()
        self.dataset_service = DatasetService()

        # Initialize embedding service
        embedding_provider = config.get("embedding_provider",
                                       self.env_config.embedding.provider)
        embedding_config = config.get("embedding_config", {
            "model": config.get("model", self.env_config.embedding.model)
        })
        self.embedding_service = EmbeddingService(
            provider=embedding_provider,
            config=embedding_config
        )

        # Initialize LLM service
        self.llm_service = get_llm_service()

    def ingest_documents(self, sources: List[str], progress_callback: Callable = None, **metadata) -> IngestionResult:
        """
        Ingest documents from sources. Supports file paths, URLs, and HuggingFace datasets.

        Args:
            sources: List of document sources (file paths, URLs, or HF dataset names)
            progress_callback: Optional callback(progress, stage, message) for progress updates
            **metadata: Additional metadata to attach to documents

        Returns:
            IngestionResult with documents and chunks
        """
        if not sources:
            return IngestionResult(documents=[], chunks=[], embedding_count=0)

        source = sources[0]
        documents: List[Document] = []

        # Check if source is a HuggingFace dataset (contains '/' or is a known HF dataset name)
        is_hf_dataset = '/' in source or source.startswith('glue') or source.startswith('squad') or source.startswith('imdb')

        if is_hf_dataset:
            # Load from HuggingFace dataset
            try:
                # Update progress: loading dataset
                if progress_callback:
                    progress_callback(10, "loading_dataset", "Loading dataset from HuggingFace...")

                hf_dataset = self.dataset_service.load(source)

                # Update progress: extracting documents
                if progress_callback:
                    total_samples = len(hf_dataset) if hasattr(hf_dataset, '__len__') else 100
                    progress_callback(20, "loading_dataset", f"Loaded {total_samples} samples, extracting documents...")

                # Extract text from dataset - try common column names
                text_column = self._find_text_column(hf_dataset)
                if text_column:
                    for i, row in enumerate(hf_dataset):
                        # Check for cancellation every document
                        if progress_callback and i % 100 == 0:
                            progress = 20 + (i + 1) / (total_samples + 1) * 30
                            progress_callback(int(progress), "loading_dataset", f"Extracted {i + 1}/{total_samples} documents...")

                        text = row.get(text_column, '')
                        if text:
                            documents.append(Document(
                                id=f"doc_{i}",
                                content=str(text),
                                source=source,
                                metadata={**metadata, "dataset_row": i, "source": source}
                            ))
                else:
                    # Fallback: use first column with string content
                    for i, row in enumerate(hf_dataset):
                        # Check for cancellation every document
                        if progress_callback and i % 100 == 0:
                            progress = 20 + (i + 1) / (total_samples + 1) * 30
                            progress_callback(int(progress), "loading_dataset", f"Extracted {i + 1}/{total_samples} documents...")

                        for key, value in row.items():
                            if isinstance(value, str) and value.strip():
                                documents.append(Document(
                                    id=f"doc_{i}",
                                    content=value,
                                    source=source,
                                    metadata={**metadata, "dataset_row": i, "column": key, "source": source}
                                ))
                                break

                # Update progress: dataset loading complete
                if progress_callback:
                    progress_callback(50, "loading_dataset", f"Extracted {len(documents)} documents successfully")

            except Exception as e:
                app_logger.error(f"Failed to load HF dataset: {e}")
                raise ValueError(f"Could not load dataset '{source}': {str(e)}")
        else:
            # Ingest from file/URL
            documents = self.ingestor.ingest(source, **metadata)

        # Update progress: chunking
        if progress_callback:
            progress_callback(55, "chunking", f"Chunking {len(documents)} documents...")

        # Use parallel chunking for better performance
        def chunk_single_document(doc):
            """Chunk a single document."""
            return self.chunker.chunk_batch([doc])

        chunks = []
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = {executor.submit(chunk_single_document, doc): doc for doc in documents}
            for future in as_completed(futures):
                doc_chunks = future.result()
                chunks.extend(doc_chunks)

        # Update progress: processing batches (embed + store)
        if progress_callback:
            try:
                progress_callback(60, "embedding", f"Processing {len(chunks)} chunks in batches...")
                app_logger.info(f"Progress callback called for batch processing: 60%")
            except Exception as e:
                app_logger.error(f"Error in progress_callback at 60%: {e}", exc_info=True)

        # Process chunks in batches with parallel embedding + storage
        batch_size = 100  # Match server batch size
        num_batches = (len(chunks) + batch_size - 1) // batch_size

        total_stored = 0
        total_failed = 0

        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(chunks))
            batch_chunks = chunks[start_idx:end_idx]

            # Process batch (embed + store)
            stats = self.ingest_batch(batch_chunks, progress_callback=None)

            total_stored += stats.get('stored', 0)
            total_failed += stats.get('failed', 0)

            # Update progress
            if progress_callback:
                progress = 60 + ((batch_idx + 1) / num_batches) * 40
                progress_callback(int(progress), "embedding", f"Processed batch {batch_idx + 1}/{num_batches}: {total_stored} stored")

        app_logger.info(f"Batch processing complete: {total_stored} stored, {total_failed} failed")

        # Check if any batches failed
        if total_failed > 0:
            app_logger.error(f"Batch processing failed: {total_failed} chunks failed to store")
            if progress_callback:
                try:
                    progress_callback(0, "error", f"Ingestion failed: {total_failed} chunks failed to store")
                    app_logger.info(f"Progress callback called for error: {total_failed} failed")
                except Exception as e:
                    app_logger.error(f"Error in progress_callback for error: {e}", exc_info=True)
            raise RuntimeError(f"Batch processing failed: {total_failed} chunks failed to store")

        # Update progress: complete
        if progress_callback:
            try:
                progress_callback(100, "complete", f"Ingestion complete: {len(documents)} documents, {total_stored} chunks stored")
                app_logger.info(f"Progress callback called for complete: 100%")
            except Exception as e:
                app_logger.error(f"Error in progress_callback at 100%: {e}", exc_info=True)

        return IngestionResult(
            documents=documents,
            chunks=chunks,
            embeddings=[],
            embedding_count=total_stored
        )

    def _find_text_column(self, dataset) -> Optional[str]:
        """Find the most likely text column in a dataset."""
        if not dataset:
            return None

        # Common text column names to check
        text_columns = ['text', 'sentence', 'content', 'document', 'review', 'input', 'query', 'passage']
        dataset_columns = dataset.column_names if hasattr(dataset, 'column_names') else list(dataset[0].keys()) if dataset else []

        for col in text_columns:
            if col in dataset_columns:
                return col

        # Fallback: return first column that has string values
        if dataset_columns:
            sample = dataset[0] if hasattr(dataset, '__getitem__') else dataset
            for col in dataset_columns:
                value = sample[col] if isinstance(sample, dict) else getattr(sample, col, None)
                if isinstance(value, str) and value.strip():
                    return col

        return dataset_columns[0] if dataset_columns else None

    def chunk_documents(self, documents: List[Document]) -> List[Chunk]:
        """
        Chunk documents into smaller pieces.

        Args:
            documents: List of documents to chunk

        Returns:
            List of chunks
        """
        return self.chunker.chunk_batch(documents)

    def generate_embeddings(self, texts: List[str]) -> BatchEmbeddingResult:
        """
        Generate embeddings for texts.

        Args:
            texts: List of texts to embed

        Returns:
            BatchEmbeddingResult with embeddings
        """
        return self.embedding_service.generate_batch_embeddings(texts)

    def store_embeddings(self, chunks: List[Chunk], embeddings: List[List[float]] = None) -> bool:
        """
        Store embeddings in vector database.

        Args:
            chunks: List of chunks to store
            embeddings: Optional pre-computed embeddings

        Returns:
            Success status
        """
        if embeddings is None:
            texts = [chunk.content for chunk in chunks]
            embedding_result = self.embedding_service.generate_batch_embeddings(texts)
            embeddings = embedding_result.embeddings

        documents = [
            {
                "content": chunk.content,
                "metadata": {
                    **chunk.metadata,
                    "document_id": chunk.document_id,
                    "chunk_id": chunk.id
                }
            }
            for chunk in chunks
        ]

        return self.vector_db.add_embeddings(
            embeddings=embeddings,
            documents=documents,
            ids=[chunk.id for chunk in chunks]
        )

    def ingest_batch(self, chunks: List[Chunk], progress_callback: Callable = None) -> Dict[str, Any]:
        """
        Process a batch of chunks: embed and store in one atomic operation.
        This is the core unit of parallel processing for ingestion.

        Args:
            chunks: List of chunks to process
            progress_callback: Optional callback(progress, stage, message) for progress updates

        Returns:
            Dict with batch stats: chunks_processed, embeddings_generated, stored, failed
        """
        batch_size = len(chunks)
        stats = {
            'chunks_processed': 0,
            'embeddings_generated': 0,
            'stored': 0,
            'failed': 0,
            'failed_indices': []
        }

        try:
            # Extract texts for embedding
            texts = [chunk.content for chunk in chunks]

            # Generate embeddings for the batch
            embedding_result = self.embedding_service.generate_batch_embeddings(texts)

            if len(embedding_result.embeddings) != batch_size:
                app_logger.warning(f"Embedding count mismatch: expected {batch_size}, got {len(embedding_result.embeddings)}")
                stats['failed_indices'] = embedding_result.failed_indices
                stats['failed'] = len(embedding_result.failed_indices)

            embeddings = embedding_result.embeddings
            stats['embeddings_generated'] = len(embeddings)

            # Prepare documents for storage
            documents = [
                {
                    "content": chunk.content,
                    "metadata": {
                        **chunk.metadata,
                        "document_id": chunk.document_id,
                        "chunk_id": chunk.id
                    }
                }
                for chunk in chunks
            ]

            # Store embeddings in vector database
            success = self.vector_db.add_embeddings(
                embeddings=embeddings,
                documents=documents,
                ids=[chunk.id for chunk in chunks]
            )

            if success:
                stats['stored'] = len(chunks)
                stats['chunks_processed'] = len(chunks)
            else:
                stats['failed'] = len(chunks)

            # Update progress
            if progress_callback:
                progress_callback(
                    int((stats['stored'] / batch_size) * 100),
                    "storing",
                    f"Processed {stats['stored']}/{batch_size} chunks"
                )

        except Exception as e:
            app_logger.error(f"Error processing batch: {e}", exc_info=True)
            stats['failed'] = batch_size
            stats['chunks_processed'] = 0

        return stats

    def retrieve(self, query: str, k: int = None) -> List[RetrievedDocument]:
        """
        Retrieve documents based on query.

        Args:
            query: Search query
            k: Number of results to retrieve

        Returns:
            List of retrieved documents
        """
        k = k or self.env_config.retrieval.k

        # Generate query embedding
        query_embedding = self.embedding_service.generate_embedding(query)

        # Query vector database
        results = self.vector_db.query(query_embedding, n_results=k)

        # Convert to RetrievedDocument format
        documents = []
        for result in results:
            doc_data = result.get("document", {})
            documents.append(RetrievedDocument(
                document_id=result.get("id", ""),
                content=doc_data.get("content", ""),
                score=1.0 - result.get("distance", 0.0) if result.get("distance") else 0.5,
                metadata=doc_data.get("metadata", {}),
                source_file=doc_data.get("metadata", {}).get("source_file")
            ))

        return documents

    def rerank(self, query: str, documents: List[RetrievedDocument],
               top_k: int = None) -> List[RerankedResult]:
        """
        Rerank documents using cross-encoder.

        Args:
            query: Original search query
            documents: Documents to rerank
            top_k: Number of top results to return

        Returns:
            List of reranked documents
        """
        top_k = top_k or self.env_config.retrieval.top_k
        return self.reranker.rerank(query, documents, top_k=top_k)

    def answer_query(self, query: str, k: int = None, top_k: int = None) -> QueryResult:
        """
        Complete RAG pipeline for a single query.

        Args:
            query: The search query
            k: Number of initial retrieval results
            top_k: Number of final results after reranking

        Returns:
            QueryResult with answer and sources
        """
        k = k or self.env_config.retrieval.k
        top_k = top_k or self.env_config.retrieval.top_k

        # Retrieve documents
        retrieved = self.retrieve(query, k)

        # Rerank documents
        reranked = self.rerank(query, retrieved, top_k)

        # Generate answer (mock implementation)
        # In production, this would use an LLM
        answer = self._generate_answer(query, reranked)

        return QueryResult(
            query=query,
            answer=answer,
            sources=[{
                "id": r.document_id,
                "content": r.content,
                "score": r.score,
                "metadata": r.metadata
            } for r in reranked],
            scores=[r.score for r in reranked],
            metadata={
                "retrieved_count": len(retrieved),
                "reranked_count": len(reranked),
                "model": self.env_config.reranker.model_name
            }
        )

    def _generate_answer(self, query: str, documents: List[RerankedResult]) -> str:
        """
        Generate answer from retrieved documents using LLM.

        Args:
            query: The search query
            documents: Reranked documents

        Returns:
            Generated answer
        """
        if not documents:
            return f"No relevant documents found in the database. Please ingest documents first using the 'Ingest' button before querying."

        # Construct context from top documents
        context_parts = []
        for i, doc in enumerate(documents[:3]):  # Use top 3 documents
            context_parts.append(f"Document {i+1}:\n{doc.content}")

        context = "\n\n".join(context_parts)

        # Construct prompt for LLM
        prompt = f"""Answer the query using the provided context. If the context doesn't contain relevant information, say so.

Query: {query}

Context:
{context}

Answer:"""

        try:
            # Generate answer using LLM service
            result = self.llm_service.generate_text(prompt)
            return result.text
        except Exception as e:
            # Fallback to mock response if LLM fails
            import logging
            logging.getLogger(__name__).warning(f"LLM generation failed: {e}")
            best_doc = documents[0]
            return f"Based on the retrieved document, the answer to '{query}' is: {best_doc.content[:300]}..."

    def evaluate_on_dataset(self, dataset_name: str, num_samples: int = 10) -> Dict[str, Any]:
        """
        Evaluate RAG performance on a dataset.

        Args:
            dataset_name: Name of the dataset to evaluate on
            num_samples: Number of samples to evaluate (default 10)

        Returns:
            Dictionary with evaluation metrics
        """
        try:
            # Load the dataset
            dataset = self.dataset_service.load(dataset_name)

            # Get samples from dataset
            samples = []
            if hasattr(dataset, '__len__'):
                # HuggingFace dataset
                for i in range(min(num_samples, len(dataset))):
                    samples.append(dataset[i])
            else:
                # Try to iterate
                for i, sample in enumerate(dataset):
                    if i >= num_samples:
                        break
                    samples.append(sample)

            if not samples:
                return {"error": "No samples found in dataset"}

            # Evaluate each sample
            results = {
                'samples_processed': 0,
                'metrics': [],
                'predictions': [],
                'ground_truths': [],
                'query_times': []
            }

            for sample in samples:
                # Try to extract question and answer from sample
                question = self._extract_field(sample, ['question', 'query', 'input', 'text'])
                ground_truth = self._extract_field(sample, ['answer', 'label', 'output', 'target'])

                # If no question/answer, try to use available fields as context
                if not question:
                    # Try to construct a question from available fields
                    if 'rule' in sample:
                        question = f"What is the rule for {sample.get('type', '')}?"
                    elif 'category' in sample:
                        question = f"What is in the {sample.get('category', '')} category?"
                    elif 'pdf' in sample:
                        question = f"What is in this document?"
                    else:
                        # Skip if no usable data
                        continue

                # Run query and measure time
                import time
                start_time = time.time()

                # Use answer_query with minimal context
                try:
                    answer = self.answer_query(question, k=3)
                    query_time = time.time() - start_time

                    # Get context from retrieval (answer is a QueryResult dataclass)
                    context = [doc.get('content', '') for doc in answer.sources]

                    # Evaluate
                    metrics = self.evaluator.evaluate(
                        generated_answer=answer.answer,
                        reference_answer=ground_truth or '',
                        context=context,
                        ground_truth=ground_truth or ''
                    )

                    results['metrics'].append({
                        'faithfulness': metrics.faithfulness,
                        'answer_relevance': metrics.answer_relevance,
                        'context_precision': metrics.context_precision,
                        'context_recall': metrics.context_recall,
                        'answer_similarity': metrics.answer_similarity,
                        'query_time': query_time
                    })
                    results['predictions'].append(answer.answer)
                    results['ground_truths'].append(ground_truth)
                    results['query_times'].append(query_time)
                    results['samples_processed'] += 1

                except Exception as e:
                    logger.error(f"Error evaluating sample: {e}")
                    results['metrics'].append({
                        'faithfulness': 0,
                        'answer_relevance': 0,
                        'context_precision': 0,
                        'context_recall': 0,
                        'answer_similarity': 0,
                        'query_time': 0,
                        'error': str(e)
                    })
                    results['samples_processed'] += 1

            # Calculate aggregate metrics
            results['aggregate_metrics'] = self._calculate_eval_aggregates(results['metrics'])

            return results

        except Exception as e:
            logger.error(f"Dataset evaluation error: {e}", exc_info=True)
            return {"error": str(e)}

    def _extract_field(self, sample: Dict, field_names: List[str]) -> Optional[str]:
        """Extract a field value from a sample using multiple possible field names."""
        if isinstance(sample, dict):
            for field in field_names:
                if field in sample:
                    return str(sample[field])
        elif hasattr(sample, '__dict__'):
            for field in field_names:
                if hasattr(sample, field):
                    return str(getattr(sample, field))
        return None

    def _calculate_eval_aggregates(self, metrics: List[Dict]) -> Dict[str, Any]:
        """Calculate aggregate metrics from evaluation results."""
        if not metrics:
            return {}

        n = len(metrics)
        return {
            'avg_faithfulness': sum(m.get('faithfulness', 0) for m in metrics) / n,
            'avg_answer_relevance': sum(m.get('answer_relevance', 0) for m in metrics) / n,
            'avg_context_precision': sum(m.get('context_precision', 0) for m in metrics) / n,
            'avg_context_recall': sum(m.get('context_recall', 0) for m in metrics) / n,
            'avg_answer_similarity': sum(m.get('answer_similarity', 0) for m in metrics) / n,
            'avg_query_time': sum(m.get('query_time', 0) for m in metrics) / n,
            'total_samples': n,
            'method': 'rag_pipeline_evaluate_on_dataset'
        }

    def load_dataset(self, source: str, config: Dict[str, Any] = None) -> None:
        """
        Load a dataset for evaluation.

        Args:
            source: Dataset source path or name
            config: Dataset configuration
        """
        self.dataset_service.load(source, config)
