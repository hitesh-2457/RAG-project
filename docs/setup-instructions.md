# Setup Instructions

## Installation

1. Install the package in editable mode:
```bash
pip install -e .
```

2. Install test dependencies (already included in pyproject.toml):
```bash
pip install pytest pytest-asyncio python-dotenv
```

## Running Tests

All tests pass successfully:
```bash
pytest tests/
```

## Python Path Configuration

The project uses a custom package structure. When running tests or scripts directly, ensure the `src` directory is in the Python path.

### Option 1: Run from project root (recommended)
```bash
cd D:/Workspace/RAG-project
python -m pytest tests/
```

### Option 2: Set PYTHONPATH
```bash
export PYTHONPATH=/path/to/RAG-project/src:$PYTHONPATH
python -m pytest tests/
```

### Option 3: Use .pth file
Create a `.pth` file in your virtual environment's `site-packages` directory:
```
echo "D:/Workspace/RAG-project/src" > myproject.pth
```

## Import Statements

Use absolute imports from the `src` directory:
```python
from src.domain.dataset import DatasetLoader, DatasetConfig
from src.domain.datasets.parsebench import ParseBenchLoader
from src.application.rag_pipeline import RAGPipeline
```

## Current Test Status

All 22 tests pass:
- **Embedding tests**: 9 tests (service, huggingface, openrouter providers)
- **Ingestion tests**: 5 tests (document ingestor, text chunker)
- **Pipeline tests**: 3 tests (ingestion, chunking, query answering)
- **Retrieval tests**: 5 tests (vector retriever, cross-encoder reranker)

## Troubleshooting

If you encounter import errors:
1. Ensure you've run `pip install -e .`
2. Check that your Python path includes the `src` directory
3. Verify all dependencies are installed: `pip install -e .`
4. Restart your Python interpreter if you modified the package structure