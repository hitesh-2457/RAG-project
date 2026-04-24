"""Controller for RAG operations."""
import threading
import time
import logging
from typing import List, Dict, Any, Optional, Callable
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..application.rag_pipeline import RAGPipeline
from ..config import RAGConfig, get_config
from ..logging_config import get_logger
from ..infra.progress_manager import progress_manager
from ..domain.models import Document, Chunk
from ..exceptions.rag_exceptions import PipelineNotInitializedError, OperationCancelledError

logger = get_logger(__name__)
app_logger = logger

class CancelledError(Exception):
    """Exception raised when an operation is cancelled."""
    pass

class RAGController:
    """Controller for RAG operations."""

    def __init__(self, pipeline: RAGPipeline):
        """
        Initialize the RAG controller.

        Args:
            pipeline: RAGPipeline instance
        """
        self.pipeline = pipeline

    def ingest_documents(self, sources: List[str], progress_id: str = None,
                        metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Ingest documents from sources.

        Args:
            sources: List of document sources
            progress_id: Optional progress tracking ID
            metadata: Additional metadata

        Returns:
            Dictionary with status and progress information
        """
        try:
            # Create progress entry if needed
            if progress_id:
                progress_manager.create_progress(
                    progress_id,
                    stage="idle",
                    message="Starting...",
                    progress=0
                )

            # Start background thread for ingestion
            def background_ingest():
                try:
                    self._perform_ingestion(sources, progress_id, metadata or {})
                except Exception as e:
                    app_logger.error(f"Ingest error: {e}", exc_info=True)
                    if progress_id:
                        progress_manager.update_progress(
                            progress_id,
                            stage="error",
                            message=str(e),
                            progress=0
                        )
                        progress_manager.stop_producer_consumer(progress_id)
                        progress_manager.cleanup_completed(progress_id)

            thread = threading.Thread(target=background_ingest)
            thread.daemon = True
            thread.start()

            return {
                "status": "success",
                "progress_id": progress_id,
                "message": "Training started in background"
            }
        except Exception as e:
            app_logger.error(f"Ingest error: {e}", exc_info=True)
            if progress_id:
                progress_manager.update_progress(
                    progress_id,
                    stage="error",
                    message=str(e),
                    progress=0
                )
            return {"error": str(e)}

    def _perform_ingestion(self, sources: List[str], progress_id: str,
                          metadata: Dict[str, Any]) -> None:
        """Perform the actual ingestion process."""
        try:
            app_logger.info(f"Background ingest started with progress_id: {progress_id}")

            # Update progress: loading dataset
            if progress_id:
                progress_manager.update_progress(
                    progress_id,
                    stage="loading_dataset",
                    message="Loading dataset...",
                    progress=5
                )
                app_logger.info(f"Progress updated for {progress_id}: loading_dataset")

            # Define progress callback for dataset loading
            def progress_callback(progress, stage, message):
                if not progress_id:
                    return
                try:
                    # Check if operation was cancelled
                    if progress_manager.is_cancelled(progress_id):
                        app_logger.info(f"Operation {progress_id} was cancelled, raising exception")
                        raise CancelledError(f"Operation '{progress_id}' was cancelled by user")

                    progress_manager.update_progress(
                        progress_id,
                        stage=stage,
                        message=message,
                        progress=progress
                    )
                    app_logger.info(f"Progress updated for {progress_id}: {stage} - {message} (progress={progress})")
                except Exception as e:
                    app_logger.error(f"Error in progress_callback: {e}", exc_info=True)

            # Ingest documents with timeout
            def ingest_with_progress():
                return self.pipeline.ingest_documents(sources, progress_callback=progress_callback, **metadata)

            try:
                with ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(ingest_with_progress)
                    result = future.result(timeout=600)  # 10 minute timeout
            except Exception as e:
                app_logger.error("Ingestion timed out after 10 minutes")
                if progress_id:
                    progress_manager.update_progress(
                        progress_id,
                        stage="error",
                        message="Ingestion timed out after 10 minutes",
                        progress=0
                    )
                return

            total_chunks = len(result.chunks) if result else 0
            chunks_processed = 0

            # Update progress: ingesting documents
            if progress_id:
                progress_manager.update_progress(
                    progress_id,
                    stage="ingesting",
                    message=f"Ingested {len(result.documents)} documents",
                    progress=15,
                    metadata={"chunks_total": total_chunks, "chunks_processed": chunks_processed}
                )
            time.sleep(0.1)

            # Update progress: chunking
            if progress_id:
                progress_manager.update_progress(
                    progress_id,
                    stage="chunking",
                    message=f"Created {total_chunks} chunks",
                    progress=25,
                    metadata={"chunks_total": total_chunks, "chunks_processed": chunks_processed}
                )
            time.sleep(0.1)

            # Store embeddings in batches for better performance
            if total_chunks > 0:
                # Get chunks from result
                chunks = result.chunks

                # Store in parallel batches with progress tracking
                batch_size = min(100, self.pipeline.vector_db.config.batch_size)
                num_batches = (total_chunks + batch_size - 1) // batch_size

                def process_batch(batch_idx):
                    """Process a single batch: embed and store."""
                    start_idx = batch_idx * batch_size
                    end_idx = min(start_idx + batch_size, total_chunks)
                    batch_chunks = chunks[start_idx:end_idx]

                    # Update progress for batch processing
                    progress = 70 + ((end_idx) / total_chunks) * 30
                    if progress_id:
                        progress_manager.update_progress(
                            progress_id,
                            stage="storing",
                            message=f"Processing batch {batch_idx + 1}/{num_batches}: {end_idx}/{total_chunks} chunks",
                            progress=int(progress),
                            metadata={"chunks_total": total_chunks, "chunks_processed": end_idx}
                        )

                    # Process the batch (embed + store)
                    try:
                        stats = self.pipeline.ingest_batch(batch_chunks)
                        return batch_idx, True, stats
                    except Exception as e:
                        app_logger.error(f"Failed to process batch {batch_idx}: {e}")
                        return batch_idx, False, {'failed': len(batch_chunks), 'error': str(e)}

                # Process batches in parallel
                with ThreadPoolExecutor(max_workers=8) as batch_executor:
                    futures = {batch_executor.submit(process_batch, i): i for i in range(num_batches)}
                    total_stored = 0
                    total_failed = 0

                    for future in as_completed(futures):
                        batch_idx, success, stats = future.result()
                        if success:
                            total_stored += stats.get('stored', 0)
                            total_failed += stats.get('failed', 0)
                            app_logger.info(f"Batch {batch_idx} completed: stored={stats.get('stored', 0)}, failed={stats.get('failed', 0)}")
                        else:
                            total_failed += stats.get('failed', 0)
                            app_logger.error(f"Batch {batch_idx} failed: {stats.get('error', 'unknown error')}")

                chunks_processed = total_stored
                app_logger.info(f"All batches completed: {total_stored} stored, {total_failed} failed")

            # Update progress: complete
            if progress_id:
                progress_manager.update_progress(
                    progress_id,
                    stage="complete",
                    message=f"Training complete! Ingested {len(result.documents)} documents with {total_chunks} chunks.",
                    progress=100,
                    metadata={"chunks_total": total_chunks, "chunks_processed": chunks_processed}
                )
                app_logger.info(f"Progress updated for {progress_id}: complete")
                # Stop consumer and clean up completed progress entry
                progress_manager.stop_producer_consumer(progress_id)
                progress_manager.cleanup_completed(progress_id)

        except Exception as e:
            app_logger.error(f"Ingest error: {e}", exc_info=True)
            if progress_id:
                progress_manager.update_progress(
                    progress_id,
                    stage="error",
                    message=str(e),
                    progress=0
                )
                app_logger.info(f"Progress updated for {progress_id}: error - {e}")
                # Stop consumer and clean up error progress entry
                progress_manager.stop_producer_consumer(progress_id)
                progress_manager.cleanup_completed(progress_id)

    def chunk_documents(self, documents: List[Document]) -> Dict[str, Any]:
        """
        Chunk ingested documents.

        Args:
            documents: List of documents to chunk

        Returns:
            Dictionary with chunking results
        """
        try:
            chunks = self.pipeline.chunk_documents(documents)
            return {
                "status": "success",
                "count": len(chunks),
                "chunks": [{
                    "id": chunk.id,
                    "content_preview": chunk.content[:100],
                    "document_id": chunk.document_id
                } for chunk in chunks]
            }
        except Exception as e:
            app_logger.error(f"Chunk error: {e}", exc_info=True)
            return {"error": str(e)}

    def embed_documents(self, chunks: List[Dict]) -> Dict[str, Any]:
        """
        Generate embeddings for documents.

        Args:
            chunks: List of chunks to embed

        Returns:
            Dictionary with embedding results
        """
        try:
            texts = [chunk.get('content', '') for chunk in chunks if isinstance(chunk, dict)]
            if not texts:
                texts = [chunk.content if hasattr(chunk, 'content') else str(chunk) for chunk in chunks]

            result = self.pipeline.embedding_service.generate_batch_embeddings(texts)

            return {
                "status": "success",
                "embeddings_count": len(result.embeddings),
                "dimension": len(result.embeddings[0]) if result.embeddings else 0,
                "model_used": result.model_used,
                "provider": result.provider
            }
        except Exception as e:
            app_logger.error(f"Embed error: {e}", exc_info=True)
            return {"error": str(e)}

    def store_embeddings(self, chunks: List[Dict]) -> Dict[str, Any]:
        """
        Store embeddings in vector database.

        Args:
            chunks: List of chunks to store

        Returns:
            Dictionary with storage results
        """
        try:
            result = self.pipeline.store_embeddings(chunks)
            return {"status": "success", "stored": result}
        except Exception as e:
            app_logger.error(f"Store error: {e}", exc_info=True)
            return {"error": str(e)}

    def retrieve_documents(self, query: str, k: int = 10) -> Dict[str, Any]:
        """
        Retrieve documents based on query.

        Args:
            query: Search query
            k: Number of results to retrieve

        Returns:
            Dictionary with retrieval results
        """
        try:
            if not query:
                return {"error": "Query is required"}

            results = self.pipeline.retrieve(query, k)
            return {
                "status": "success",
                "query": query,
                "results": [{
                    "id": r.document_id,
                    "content": r.content,
                    "score": r.score,
                    "metadata": r.metadata
                } for r in results]
            }
        except Exception as e:
            app_logger.error(f"Retrieve error: {e}", exc_info=True)
            return {"error": str(e)}

    def rerank_documents(self, query: str, documents: List[Dict],
                        top_k: int = 10) -> Dict[str, Any]:
        """
        Rerank documents using cross-encoder.

        Args:
            query: Search query
            documents: Documents to rerank
            top_k: Number of top results to return

        Returns:
            Dictionary with reranked results
        """
        try:
            if not query or not documents:
                return {"error": "Query and documents are required"}

            # Convert documents to RetrievedDocument objects
            from ..domain.retrieval import RetrievedDocument
            retrieved_docs = []
            for doc in documents:
                retrieved_docs.append(RetrievedDocument(
                    document_id=doc.get('id', ''),
                    content=doc.get('content', ''),
                    score=doc.get('score', 0.0),
                    metadata=doc.get('metadata', {})
                ))

            results = self.pipeline.rerank(query, retrieved_docs, top_k)
            return {
                "status": "success",
                "reranked": [{
                    "id": r.document_id,
                    "content": r.content,
                    "score": r.score,
                    "metadata": r.metadata
                } for r in results]
            }
        except Exception as e:
            app_logger.error(f"Rerank error: {e}", exc_info=True)
            return {"error": str(e)}

    def answer_query(self, query: str, k: int = None, top_k: int = None) -> Dict[str, Any]:
        """
        Complete RAG pipeline for a single query.

        Args:
            query: The search query
            k: Number of initial retrieval results
            top_k: Number of final results after reranking

        Returns:
            Dictionary with query results
        """
        try:
            if not query:
                return {"error": "Query is required"}

            result = self.pipeline.answer_query(query, k, top_k)
            return {"status": "success", "result": {
                "query": result.query,
                "answer": result.answer,
                "sources": result.sources,
                "scores": result.scores,
                "metadata": result.metadata
            }}
        except Exception as e:
            app_logger.error(f"Answer error: {e}", exc_info=True)
            return {"error": str(e)}

    def evaluate(self, dataset_name: str, num_samples: int = 10,
                progress_id: str = None) -> Dict[str, Any]:
        """
        Evaluate RAG performance.

        Args:
            dataset_name: Name of dataset to evaluate on
            num_samples: Number of samples to evaluate
            progress_id: Optional progress tracking ID

        Returns:
            Dictionary with evaluation results
        """
        try:
            # Create progress entry if needed
            if progress_id:
                progress_manager.create_progress(
                    progress_id,
                    stage="idle",
                    message="Starting...",
                    progress=0
                )

            # Start background thread for evaluation
            def background_evaluate():
                try:
                    self._perform_evaluation(dataset_name, num_samples, progress_id)
                except Exception as e:
                    app_logger.error(f"Evaluate error: {e}", exc_info=True)
                    if progress_id:
                        progress_manager.update_progress(
                            progress_id,
                            stage="error",
                            message=str(e),
                            progress=0
                        )
                        progress_manager.stop_producer_consumer(progress_id)
                        progress_manager.cleanup_completed(progress_id)

            thread = threading.Thread(target=background_evaluate)
            thread.daemon = True
            thread.start()

            return {
                "status": "success",
                "progress_id": progress_id,
                "message": "Evaluation started in background"
            }
        except Exception as e:
            app_logger.error(f"Evaluate error: {e}", exc_info=True)
            if progress_id:
                progress_manager.update_progress(
                    progress_id,
                    stage="error",
                    message=str(e),
                    progress=0
                )
            return {"error": str(e)}

    def _perform_evaluation(self, dataset_name: str, num_samples: int,
                          progress_id: str) -> None:
        """Perform the actual evaluation process."""
        try:
            # Update progress: loading dataset
            if progress_id:
                progress_manager.update_progress(
                    progress_id,
                    stage="loading_dataset",
                    message=f"Loading {dataset_name}...",
                    progress=5
                )

            # Define progress callback for evaluation
            def eval_progress_callback(progress, stage, message):
                if progress_id:
                    # Check if operation was cancelled
                    if progress_manager.is_cancelled(progress_id):
                        app_logger.info(f"Operation {progress_id} was cancelled, raising exception")
                        raise CancelledError(f"Operation '{progress_id}' was cancelled by user")

                    progress_manager.update_progress(
                        progress_id,
                        stage=stage,
                        message=message,
                        progress=progress
                    )
                    app_logger.info(f"Progress updated for {progress_id}: {stage} - {message}")

            # Load dataset with timeout
            try:
                with ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(lambda: self.pipeline.dataset_service.load(dataset_name))
                    dataset = future.result(timeout=300)  # 5 minute timeout
            except Exception as e:
                app_logger.error("Dataset loading timed out after 5 minutes")
                if progress_id:
                    progress_manager.update_progress(
                        progress_id,
                        stage="error",
                        message="Dataset loading timed out after 5 minutes",
                        progress=0
                    )
                return
            except Exception as e:
                app_logger.error(f"Failed to load dataset: {e}")
                if progress_id:
                    progress_manager.update_progress(
                        progress_id,
                        stage="error",
                        message=f"Failed to load dataset: {e}",
                        progress=0
                    )
                return

            # Get actual sample count from loaded dataset
            actual_samples = min(num_samples, len(dataset)) if hasattr(dataset, '__len__') else num_samples

            # Update progress: generating queries
            if progress_id:
                progress_manager.update_progress(
                    progress_id,
                    stage="generating_queries",
                    message=f"Preparing {actual_samples} test samples...",
                    progress=15,
                    metadata={"samples_total": actual_samples, "samples_processed": 0}
                )

            # Evaluate with progress updates
            samples_processed = 0

            try:
                # Prepare samples from already-loaded dataset
                samples = []
                if hasattr(dataset, '__len__'):
                    for i in range(min(actual_samples, len(dataset))):
                        samples.append(dataset[i])
                else:
                    for i, sample in enumerate(dataset):
                        if i >= actual_samples:
                            break
                        samples.append(sample)

                # Evaluate each sample with progress updates
                results = {
                    'samples_processed': 0,
                    'metrics': [],
                    'predictions': [],
                    'ground_truths': [],
                    'query_times': []
                }

                for i, sample in enumerate(samples):
                    # Check for cancellation before each sample
                    if progress_id and progress_manager.is_cancelled(progress_id):
                        app_logger.info(f"Evaluation {progress_id} was cancelled")
                        if progress_id:
                            progress_manager.update_progress(
                                progress_id,
                                stage="cancelled",
                                message="Evaluation cancelled by user",
                                progress=int((i / actual_samples) * 100)
                            )
                        return

                    # Update progress for each sample
                    progress = 15 + ((i + 1) / actual_samples) * 75
                    if progress_id:
                        progress_manager.update_progress(
                            progress_id,
                            stage="evaluating",
                            message=f"Evaluating sample {i + 1}/{actual_samples}",
                            progress=int(progress),
                            metadata={"samples_total": actual_samples, "samples_processed": i + 1}
                        )

                    # Try to extract question and answer from sample
                    question = self.pipeline._extract_field(sample, ['question', 'query', 'input', 'text'])
                    ground_truth = self.pipeline._extract_field(sample, ['answer', 'label', 'output', 'target'])

                    if not question:
                        if 'rule' in sample:
                            question = f"What is the rule for {sample.get('type', '')}?"
                        elif 'category' in sample:
                            question = f"What is in the {sample.get('category', '')} category?"
                        elif 'pdf' in sample:
                            question = f"What is in this document?"
                        else:
                            continue

                    # Run query and measure time with timeout (2 minutes per query)
                    import time
                    start_time = time.time()

                    try:
                        with ThreadPoolExecutor(max_workers=1) as executor:
                            future = executor.submit(lambda: self.pipeline.answer_query(question, k=3))
                            answer = future.result(timeout=120)  # 2 minute timeout
                        query_time = time.time() - start_time

                        context = [doc.get('content', '') for doc in answer.sources]

                        eval_metrics = self.pipeline.evaluator.evaluate(
                            generated_answer=answer.answer,
                            reference_answer=ground_truth or '',
                            context=context,
                            ground_truth=ground_truth or ''
                        )

                        results['metrics'].append({
                            'faithfulness': eval_metrics.faithfulness,
                            'answer_relevance': eval_metrics.answer_relevance,
                            'context_precision': eval_metrics.context_precision,
                            'context_recall': eval_metrics.context_recall,
                            'answer_similarity': eval_metrics.answer_similarity,
                            'query_time': query_time
                        })
                        results['predictions'].append(answer.answer)
                        results['ground_truths'].append(ground_truth)
                        results['query_times'].append(query_time)
                        results['samples_processed'] += 1
                        samples_processed = i + 1

                    except Exception as e:
                        app_logger.error(f"Error evaluating sample {i}: {e}")
                        query_time = time.time() - start_time
                        results['metrics'].append({
                            'faithfulness': 0,
                            'answer_relevance': 0,
                            'context_precision': 0,
                            'context_recall': 0,
                            'answer_similarity': 0,
                            'query_time': query_time,
                            'error': str(e)
                        })
                        results['samples_processed'] += 1
                        samples_processed = i + 1

                # Calculate aggregate metrics
                results['aggregate_metrics'] = self.pipeline._calculate_eval_aggregates(results['metrics'])

                # Log evaluation results
                app_logger.info(f"Evaluation complete for {dataset_name}:")
                app_logger.info(f"  Samples processed: {samples_processed}")
                if results.get('aggregate_metrics'):
                    agg = results['aggregate_metrics']
                    app_logger.info(f"  Faithfulness: {agg.get('avg_faithfulness', 0):.4f}")
                    app_logger.info(f"  Answer Relevance: {agg.get('avg_answer_relevance', 0):.4f}")
                    app_logger.info(f"  Context Precision: {agg.get('avg_context_precision', 0):.4f}")
                    app_logger.info(f"  Context Recall: {agg.get('avg_context_recall', 0):.4f}")
                    app_logger.info(f"  Answer Similarity: {agg.get('avg_answer_similarity', 0):.4f}")
                    app_logger.info(f"  Avg Query Time: {agg.get('avg_query_time', 0):.4f}s")

                # Update progress: complete
                if progress_id:
                    # Prepare metadata with metrics if available
                    eval_metadata = {
                        "samples_total": actual_samples,
                        "samples_processed": samples_processed
                    }
                    if results.get('aggregate_metrics'):
                        eval_metadata["metrics"] = results
                    progress_manager.update_progress(
                        progress_id,
                        stage="complete",
                        message=f"Evaluation complete! Processed {samples_processed} samples.",
                        progress=100,
                        metadata=eval_metadata
                    )
                    # Stop consumer and clean up completed progress entry
                    progress_manager.stop_producer_consumer(progress_id)
                    progress_manager.cleanup_completed(progress_id)

            except Exception as e:
                app_logger.error(f"Evaluation dataset error: {e}")
                if progress_id:
                    progress_manager.update_progress(
                        progress_id,
                        stage="error",
                        message=str(e),
                        progress=0
                    )
                    # Stop consumer and clean up error progress entry
                    progress_manager.stop_producer_consumer(progress_id)
                    progress_manager.cleanup_completed(progress_id)

        except Exception as e:
            app_logger.error(f"Evaluate error: {e}", exc_info=True)
            if progress_id:
                progress_manager.update_progress(
                    progress_id,
                    stage="error",
                    message=str(e),
                    progress=0
                )
                # Stop consumer and clean up error progress entry
                progress_manager.stop_producer_consumer(progress_id)
                progress_manager.cleanup_completed(progress_id)