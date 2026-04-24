"""ParseBench dataset integration."""
from typing import Optional, Dict, Any
from datasets import load_dataset
from .dataset import DatasetLoader, DatasetConfig

class ParseBenchLoader(DatasetLoader):
    """Specialized loader for ParseBench dataset."""

    def __init__(self, config: DatasetConfig = None):
        default_config = DatasetConfig(
            format='huggingface',
            cache_dir="./data/cache",
            validation_split=0.1,
            test_split=0.2,
            shuffle=True
        )
        super().__init__(config or default_config)

    def load_parsebench(self, version: str = "v1"):
        """Load ParseBench dataset from HuggingFace."""
        dataset_name = f"parsebench/{version}"
        dataset = load_dataset(dataset_name, cache_dir=self.config.cache_dir)

        # Convert to standard format
        if 'train' in dataset:
            return self.preprocess(dataset['train'])
        return self.preprocess(dataset)

    def get_parsing_metrics(self, dataset) -> Dict[str, float]:
        """Calculate parsing quality metrics."""
        from .metrics.parsing_metrics import calculate_parsing_metrics
        return calculate_parsing_metrics(dataset)