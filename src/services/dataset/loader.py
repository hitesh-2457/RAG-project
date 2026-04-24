"""Dataset loading service."""
from typing import Optional, Dict, Any, Union
from src.domain.dataset import DatasetLoader, DatasetConfig
import pandas as pd
from datasets import Dataset as HFDataset
from src.logging_config import get_logger

logger = get_logger(__name__)
app_logger = logger  # Alias for compatibility


class DatasetService:
    """Service for dataset loading and processing."""

    def __init__(self, config: DatasetConfig = None):
        """
        Initialize the dataset service.

        Args:
            config: Dataset configuration
        """
        self.config = config or DatasetConfig(format='huggingface')
        self.current_dataset: Optional[Any] = None

    def load(self, source: str, dataset_config: Dict[str, Any] = None) -> HFDataset:
        """
        Load dataset from source.

        Args:
            source: Path or name of dataset source
            dataset_config: Configuration for dataset loading

        Returns:
            Loaded dataset
        """
        config = self.config
        if dataset_config:
            config = DatasetConfig(
                format=dataset_config.get('format', config.format),
                cache_dir=dataset_config.get('cache_dir', config.cache_dir),
                validation_split=dataset_config.get('validation_split', config.validation_split),
                test_split=dataset_config.get('test_split', config.test_split),
                shuffle=dataset_config.get('shuffle', config.shuffle),
                preprocessing=dataset_config.get('preprocessing', config.preprocessing)
            )

        if config.format == 'huggingface':
            dataset = self._load_huggingface(source)
        elif config.format == 'json':
            dataset = self._load_json(source)
        elif config.format == 'parquet':
            dataset = self._load_parquet(source)
        elif config.format == 'csv':
            dataset = self._load_csv(source)
        else:
            raise ValueError(f"Unsupported format: {config.format}")

        # Store current dataset for UI access
        self.current_dataset = dataset
        return dataset

    def _load_huggingface(self, dataset_name: str) -> HFDataset:
        """Load dataset from HuggingFace Hub."""
        import threading
        import time
        from datasets import load_dataset

        # Use a thread with timeout to prevent infinite hangs
        result = {'dataset': None, 'error': None}

        def load():
            try:
                result['dataset'] = load_dataset(dataset_name, cache_dir=self.config.cache_dir)
            except Exception as e:
                result['error'] = e

        # Start loading in a thread
        thread = threading.Thread(target=load)
        thread.daemon = True
        thread.start()

        # Wait for completion with timeout (5 minutes)
        thread.join(timeout=300)

        if result['error']:
            raise result['error']

        if thread.is_alive():
            raise TimeoutError(f"Dataset loading timed out after 5 minutes: {dataset_name}")

        dataset = result['dataset']

        # Try to get train split first
        if 'train' in dataset:
            return dataset['train']

        # If no train split, try common split names in order of preference
        preferred_splits = ['validation', 'test', 'dev', 'eval']
        for split in preferred_splits:
            if split in dataset:
                return dataset[split]

        # Fallback: return the first split with the most samples
        if hasattr(dataset, 'keys'):
            splits = list(dataset.keys())
            if splits:
                # Return largest split
                return max(dataset.values(), key=lambda x: len(x))

        # Last resort: return first available
        return list(dataset.values())[0] if dataset else None

    def _load_json(self, filepath: str) -> HFDataset:
        """Load dataset from JSON file."""
        import json
        with open(filepath, 'r') as f:
            data = json.load(f)

        if isinstance(data, list):
            records = data
        elif isinstance(data, dict) and 'data' in data:
            records = data['data']
        else:
            records = [data]

        return HFDataset.from_pandas(pd.DataFrame(records))

    def _load_parquet(self, filepath: str) -> HFDataset:
        """Load dataset from Parquet file."""
        import pyarrow.parquet as pq
        table = pq.read_table(filepath)
        return HFDataset.from_arrow(table)

    def _load_csv(self, filepath: str) -> HFDataset:
        """Load dataset from CSV file."""
        df = pd.read_csv(filepath)
        return HFDataset.from_pandas(df)

    def split_dataset(self, dataset: HFDataset) -> Dict[str, HFDataset]:
        """Split dataset into train/validation/test sets."""
        if self.config.validation_split == 0 and self.config.test_split == 0:
            return {'train': dataset}

        total_size = len(dataset)
        test_size = int(total_size * self.config.test_split)
        validation_size = int(total_size * self.config.validation_split)
        train_size = total_size - test_size - validation_size

        if train_size <= 0:
            raise ValueError("Dataset too small for configured splits")

        if self.config.shuffle:
            dataset = dataset.shuffle(seed=self.config.seed)

        splits = {}
        start_idx = 0

        if train_size > 0:
            splits['train'] = dataset.select(range(start_idx, start_idx + train_size))
            start_idx += train_size

        if validation_size > 0:
            splits['validation'] = dataset.select(range(start_idx, start_idx + validation_size))
            start_idx += validation_size

        if test_size > 0:
            splits['test'] = dataset.select(range(start_idx, start_idx + test_size))

        return splits

    def preprocess(self, dataset: HFDataset) -> HFDataset:
        """Apply preprocessing transformations."""
        if not self.config.preprocessing:
            return dataset

        processed_data = dataset
        for step_name, step_config in self.config.preprocessing.items():
            if step_name == 'filter':
                processed_data = self._apply_filter(processed_data, step_config)
            elif step_name == 'map':
                processed_data = processed_data.map(step_config)
            elif step_name == 'remove_columns':
                processed_data = processed_data.remove_columns(step_config)

        return processed_data

    def _apply_filter(self, dataset: HFDataset, filter_config: Dict) -> HFDataset:
        """Apply filtering to dataset."""
        field = filter_config['field']
        value = filter_config['value']
        operator = filter_config.get('operator', 'equals')

        if operator == 'equals':
            return dataset.filter(lambda x: x.get(field) == value)
        elif operator == 'contains':
            return dataset.filter(lambda x: value in str(x.get(field, '')))
        elif operator == 'greater_than':
            return dataset.filter(lambda x: x.get(field, 0) > value)
        else:
            raise ValueError(f"Unsupported operator: {operator}")