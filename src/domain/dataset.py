"""Domain services for dataset loading and processing."""
from typing import Optional, List, Dict, Any, Union
from dataclasses import dataclass
import json
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset, Dataset as HFDataset

from ..models import DatasetConfig


class DatasetLoader:
    """Universal dataset loader supporting multiple formats."""

    SUPPORTED_FORMATS: List[str] = ['json', 'parquet', 'csv', 'huggingface']

    def __init__(self, config: DatasetConfig):
        self.config: DatasetConfig = config
        self._validate_config()

    def _validate_config(self) -> None:
        """Validate dataset configuration."""
        if self.config.format not in self.SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported format: {self.config.format}")
        if not (0 <= self.config.validation_split < 1):
            raise ValueError("validation_split must be between 0 and 1")
        if not (0 <= self.config.test_split < 1):
            raise ValueError("test_split must be between 0 and 1")

    def load(self, source: str) -> HFDataset:
        """Load dataset from source based on format."""
        if self.config.format == 'huggingface':
            return self._load_huggingface(source)
        elif self.config.format == 'json':
            return self._load_json(source)
        elif self.config.format == 'parquet':
            return self._load_parquet(source)
        elif self.config.format == 'csv':
            return self._load_csv(source)
        else:
            raise ValueError(f"Unsupported format: {self.config.format}")

    def _load_huggingface(self, dataset_name: str) -> HFDataset:
        """Load dataset from HuggingFace Hub."""
        dataset = load_dataset(dataset_name, cache_dir=self.config.cache_dir)
        return dataset['train'] if 'train' in dataset else list(dataset.values())[0]

    def _load_json(self, filepath: str) -> HFDataset:
        """Load dataset from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)

        # Handle both list of dicts and dict with 'data' key
        if isinstance(data, list):
            records = data
        elif isinstance(data, dict) and 'data' in data:
            records = data['data']
        else:
            records = [data]

        return HFDataset.from_pandas(pd.DataFrame(records))

    def _load_parquet(self, filepath: str) -> HFDataset:
        """Load dataset from Parquet file."""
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

        # Calculate split sizes
        total_size = len(dataset)
        test_size = int(total_size * self.config.test_split)
        validation_size = int(total_size * self.config.validation_split)
        train_size = total_size - test_size - validation_size

        if train_size <= 0:
            raise ValueError("Dataset too small for configured splits")

        # Shuffle if configured
        if self.config.shuffle:
            dataset = dataset.shuffle(seed=self.config.seed)

        # Perform splits
        splits: Dict[str, HFDataset] = {}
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

        # Apply preprocessing steps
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


__all__ = ['DatasetLoader', 'DatasetConfig']
