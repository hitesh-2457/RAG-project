"""Controller for dataset operations."""
import logging
from typing import List, Dict, Any

from ..application.rag_pipeline import RAGPipeline
from ..logging_config import get_logger

logger = get_logger(__name__)
app_logger = logger

class DatasetController:
    """Controller for dataset operations."""

    def __init__(self, pipeline: RAGPipeline):
        """
        Initialize the dataset controller.

        Args:
            pipeline: RAGPipeline instance
        """
        self.pipeline = pipeline

    def load_dataset(self, dataset_source: str, dataset_config: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Load a dataset for evaluation.

        Args:
            dataset_source: Dataset source path or name
            dataset_config: Dataset configuration

        Returns:
            Dictionary with load status
        """
        try:
            if not dataset_source:
                return {"error": "Dataset source is required"}

            self.pipeline.load_dataset(dataset_source, dataset_config)
            return {"status": "success", "dataset": dataset_source}
        except Exception as e:
            app_logger.error(f"Dataset load error: {e}", exc_info=True)
            return {"error": str(e)}

    def get_dataset_splits(self) -> Dict[str, Any]:
        """
        Get dataset splits information.

        Returns:
            Dictionary with dataset split information
        """
        try:
            # Check if dataset is loaded
            if hasattr(self.pipeline.dataset_service, 'current_dataset') and self.pipeline.dataset_service.current_dataset:
                dataset = self.pipeline.dataset_service.current_dataset
                # Handle both DatasetDict (with splits) and single Dataset
                if hasattr(dataset, 'keys'):
                    # DatasetDict with multiple splits
                    info = {
                        "splits": list(dataset.keys()),
                        "total_samples": sum(len(split) for split in dataset.values())
                    }
                else:
                    # Single Dataset
                    info = {
                        "splits": ["data"],
                        "total_samples": len(dataset)
                    }
            else:
                info = {"splits": [], "total_samples": 0}

            return {"status": "success", "info": info}
        except Exception as e:
            app_logger.error(f"Dataset splits error: {e}", exc_info=True)
            return {"error": str(e)}

    def get_dataset_samples(self, num_samples: int = 5, offset: int = 0) -> Dict[str, Any]:
        """
        Get sample data from the loaded dataset.

        Args:
            num_samples: Number of samples to retrieve
            offset: Offset for sampling

        Returns:
            Dictionary with dataset samples
        """
        try:
            if not hasattr(self.pipeline.dataset_service, 'current_dataset') or not self.pipeline.dataset_service.current_dataset:
                return {"error": "No dataset loaded. Please load a dataset first."}

            dataset = self.pipeline.dataset_service.current_dataset
            samples = []

            # Get column names
            columns = dataset.column_names if hasattr(dataset, 'column_names') else []

            # Extract sample data
            for i in range(offset, min(offset + num_samples, len(dataset))):
                sample = dataset[i]
                # Clean sample data for JSON serialization
                cleaned_sample = {"id": f"sample_{i}"}
                for key, value in sample.items():
                    if isinstance(value, (str, int, float, bool, type(None))):
                        cleaned_sample[key] = value
                    elif isinstance(value, (list, dict)):
                        cleaned_sample[key] = str(value)[:200]  # Truncate long values
                    else:
                        cleaned_sample[key] = str(value)
                samples.append(cleaned_sample)

            return {
                "status": "success",
                "samples": samples,
                "columns": columns,
                "total_available": len(dataset)
            }
        except Exception as e:
            app_logger.error(f"Dataset samples error: {e}", exc_info=True)
            return {"error": str(e)}