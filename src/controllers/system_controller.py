"""Controller for system operations."""
import logging
from datetime import datetime, timezone
from typing import Dict, Any

from ..application.rag_pipeline import RAGPipeline
from ..infra.progress_manager import progress_manager
from ..logging_config import get_logger

logger = get_logger(__name__)
app_logger = logger

class SystemController:
    """Controller for system operations."""

    def __init__(self, pipeline: RAGPipeline, pipeline_manager):
        """
        Initialize the system controller.

        Args:
            pipeline: RAGPipeline instance
            pipeline_manager: PipelineManager instance
        """
        self.pipeline = pipeline
        self.pipeline_manager = pipeline_manager

    def get_health_status(self) -> Dict[str, Any]:
        """
        Get health check status with detailed information.

        Returns:
            Dictionary with health status
        """
        # Check pipeline status
        pipeline_ready = self.pipeline_manager.is_ready
        db_connected = False
        collection_exists = False
        embedded_datasets = []

        if pipeline_ready:
            try:
                pipeline = self.pipeline_manager.pipeline
                db_connected = pipeline.vector_db.connected if hasattr(pipeline, 'vector_db') else False
                collection_exists = pipeline.vector_db._collection is not None if hasattr(pipeline, 'vector_db') else False

                # Get embedded datasets from the collection metadata
                if collection_exists:
                    try:
                        collection = pipeline.vector_db._collection
                        # Get all documents to find unique dataset sources
                        results = collection.get(include=['metadatas'], limit=1000)
                        metadatas = results.get('metadatas', [])
                        datasets = set()
                        for meta in metadatas:
                            if isinstance(meta, dict):
                                # Check for dataset_split first
                                if 'dataset_split' in meta:
                                    datasets.add(meta['dataset_split'])
                                # Check for 'sources' list (new format)
                                elif 'sources' in meta:
                                    sources = meta['sources']
                                    if isinstance(sources, list):
                                        datasets.update(sources)
                                    elif isinstance(sources, str):
                                        datasets.add(sources)
                                # Fallback to single source field
                                elif 'source' in meta:
                                    datasets.add(meta['source'])
                        embedded_datasets = list(datasets)
                    except Exception:
                        embedded_datasets = []
            except Exception:
                db_connected = False
                collection_exists = False

        # Check for active operations
        active_operations = progress_manager.get_active_operations()

        return {
            "status": "ok",
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "pipeline": {
                "ready": pipeline_ready,
                "database": {
                    "connected": db_connected,
                    "collection_exists": collection_exists,
                    "provider": "chroma",
                    "embedded_datasets": embedded_datasets
                } if pipeline_ready else None
            },
            "active_operations": active_operations,
            "operation_count": len(active_operations)
        }

    def get_embedded_datasets(self) -> Dict[str, Any]:
        """
        Get list of datasets that have been embedded in the database.

        Returns:
            Dictionary with embedded datasets
        """
        if not self.pipeline_manager.is_ready:
            return {"error": "Pipeline not initialized"}

        try:
            pipeline = self.pipeline_manager.pipeline
            collection = pipeline.vector_db._collection

            if not collection:
                return {"embedded_datasets": []}

            # Get all documents to find unique dataset sources
            results = collection.get(include=['metadatas'], limit=10000)
            metadatas = results.get('metadatas', [])
            datasets = set()

            for meta in metadatas:
                if isinstance(meta, dict):
                    # Check for dataset_split first
                    if 'dataset_split' in meta:
                        datasets.add(meta['dataset_split'])
                    # Check for 'sources' list (new format)
                    elif 'sources' in meta:
                        sources = meta['sources']
                        if isinstance(sources, list):
                            datasets.update(sources)
                        elif isinstance(sources, str):
                            datasets.add(sources)
                    # Fallback to single source field
                    elif 'source' in meta:
                        datasets.add(meta['source'])

            return {"embedded_datasets": list(datasets)}
        except Exception as e:
            app_logger.error(f"Failed to get embedded datasets: {e}", exc_info=True)
            return {"error": str(e)}

    def get_config(self) -> Dict[str, Any]:
        """
        Get current pipeline configuration.

        Returns:
            Dictionary with configuration status
        """
        if self.pipeline_manager.is_ready:
            return {
                "status": "ready",
                "config": self.pipeline_manager.pipeline.config
            }
        return {"status": "not_ready"}

    def initialize_pipeline(self, config_dict: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Initialize the pipeline with optional config.

        Args:
            config_dict: Optional configuration dictionary

        Returns:
            Dictionary with initialization status
        """
        try:
            success = self.pipeline_manager.initialize()

            if success:
                return {"status": "success", "message": "Pipeline initialized"}
            else:
                return {"status": "error", "message": "Failed to initialize pipeline"}
        except Exception as e:
            app_logger.error(f"Pipeline init error: {e}", exc_info=True)
            return {"status": "error", "message": str(e)}

    def reset_database(self) -> Dict[str, Any]:
        """
        Reset the vector database.

        Returns:
            Dictionary with reset status
        """
        try:
            if not self.pipeline_manager.is_ready:
                return {"error": "Pipeline not initialized"}

            pipeline = self.pipeline_manager.pipeline
            pipeline.vector_db.disconnect()
            pipeline.vector_db.connect()
            pipeline.vector_db.create_collection()

            app_logger.info("Database reset successfully")
            return {"status": "success", "message": "Database reset complete"}
        except Exception as e:
            app_logger.error(f"Database reset error: {e}", exc_info=True)
            return {"error": str(e)}

    def stop_training(self, progress_id: str) -> Dict[str, Any]:
        """
        Gracefully stop a training operation using cancellation token.

        Args:
            progress_id: ID of the progress to stop

        Returns:
            Dictionary with stop status
        """
        progress = progress_manager.get_progress(progress_id)
        if not progress:
            return {"error": f"Progress ID '{progress_id}' not found"}

        # Set the operation as cancelled
        callback = progress_manager.get_cancelled_callback(progress_id)
        progress_manager.set_cancelled(progress_id)

        app_logger.info(f"Training stopped: {progress_id}")

        # Update progress to show it was cancelled
        progress_manager.update_progress(
            progress_id,
            stage="cancelled",
            message="Training cancelled by user",
            progress=progress.progress
        )
        # Stop consumer and clean up cancelled progress entry
        progress_manager.stop_producer_consumer(progress_id)
        progress_manager.cleanup_completed(progress_id)

        # Execute cancellation callback if available
        if callback:
            try:
                callback()
            except Exception as e:
                app_logger.error(f"Error executing cancellation callback: {e}")

        return {
            "status": "success",
            "message": f"Training '{progress_id}' stopped",
            "progress_id": progress_id
        }