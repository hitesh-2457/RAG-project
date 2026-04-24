"""Utility functions for RAG application."""
import os
import json
import hashlib
from typing import List, Dict, Any, Optional
from datetime import datetime


def generate_id(text: str, prefix: str = "") -> str:
    """Generate a deterministic ID from text content."""
    hash_value = hashlib.md5(text.encode()).hexdigest()[:12]
    return f"{prefix}{hash_value}" if prefix else hash_value


def format_timestamp(dt: Optional[datetime] = None) -> str:
    """Format datetime as ISO 8601 string."""
    if dt is None:
        dt = datetime.utcnow()
    return dt.isoformat() + "Z"


def safe_get(data: Dict[str, Any], *keys, default=None) -> Any:
    """Safely get nested dictionary values."""
    for key in keys:
        if isinstance(data, dict):
            data = data.get(key, default)
        else:
            return default
    return data


def chunk_list(items: List[Any], chunk_size: int) -> List[List[Any]]:
    """Split a list into chunks of specified size."""
    return [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]


def validate_embedding_dimension(embeddings: List[List[float]], expected_dim: int) -> bool:
    """Validate that all embeddings have the expected dimension."""
    if not embeddings:
        return True
    return all(len(e) == expected_dim for e in embeddings)


def merge_dicts(*dicts: Dict[str, Any]) -> Dict[str, Any]:
    """Merge multiple dictionaries, with later ones taking precedence."""
    result = {}
    for d in dicts:
        if d:
            result.update(d)
    return result


def load_json_file(filepath: str) -> Dict[str, Any]:
    """Load and parse a JSON file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json_file(filepath: str, data: Dict[str, Any]) -> None:
    """Save data to a JSON file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, default=str)


def ensure_directory(path: str) -> str:
    """Ensure a directory exists, create if not."""
    os.makedirs(path, exist_ok=True)
    return path


def get_file_extension(filepath: str) -> str:
    """Get file extension in lowercase."""
    return os.path.splitext(filepath)[1].lower()


def is_valid_file_extension(filepath: str, valid_extensions: set) -> bool:
    """Check if file has a valid extension."""
    return get_file_extension(filepath) in valid_extensions
