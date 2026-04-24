# Production RAG Application

A comprehensive Retrieval-Augmented Generation (RAG) system built with Python, implementing production-grade practices including:

- **Clean Architecture**: Separation of domain logic from infrastructure
- **Modular Design**: Pluggable components for easy maintenance and testing
- **Type Safety**: Full type hints throughout the codebase
- **Test Coverage**: 22 passing unit and integration tests

## Project Structure

```
RAG-project/
├── src/
│   ├── domain/              # Business logic (entities, services)
│   │   ├── ingestion.py     # Document ingestion & chunking
│   │   ├── semantic_chunker.py  # Semantic-aware text chunking
│   │   ├── retrieval.py     # Vector search & reranking
│   │   ├── evaluation.py    # RAG metrics & evaluation
│   │   └── models.py        # Domain data models
│   ├── application/         # Use cases & orchestration
│   │   └── rag_pipeline.py  # Main RAG pipeline
│   ├── services/            # External service integrations
│   │   ├── embedding/       # Embedding providers (HuggingFace, OpenRouter)
│   │   ├── retrieval/       # Retrieval services
│   │   ├── dataset/         # Dataset services
│   │   └── llm/            # LLM providers (OpenAI, Anthropic, HuggingFace, OpenRouter)
│   ├── infra/               # Infrastructure implementations
│   │   ├── vector_db.py     # Vector database abstraction
│   │   └── progress_manager.py  # Real-time progress tracking
│   ├── models/              # Data models (POJOs)
│   └── logging_config.py    # Structured logging
├── tests/                   # Unit & integration tests
├── docs/                    # Documentation
│   ├── project-details.md
│   ├── implementation-complete.md
│   └── setup-instructions.md
├── templates/               # HTML templates for web UI
├── server.py                # Flask web server with SocketIO
├── requirements.txt         # Python dependencies
├── pyproject.toml           # Project configuration
└── .env.example             # Environment variable template
```

## Features

### Document Ingestion & Chunking
- Load documents from files, URLs, or HuggingFace datasets
- Configurable chunking (default 600 chars with 100 overlap)
- **Semantic chunking** using sentence-transformers for context-aware splitting
- **Multi-dataset support**: Track multiple datasets in same database via metadata

### Embedding Generation
- Multi-provider support (HuggingFace, OpenRouter)
- Automatic caching for efficiency
- Batch embedding generation with parallel processing
- **Embedding dimension validation** with automatic collection recreation

### Vector Search & Retrieval
- ChromaDB integration with persistent storage
- Configurable k-nearest neighbors
- **Dataset split filtering** for targeted searches
- **Metadata flattening** for ChromaDB compatibility

### Reranking
- Cross-encoder reranking for relevance
- Configurable top-k results
- Score normalization

### LLM Answer Generation
- Multi-provider LLM support (OpenAI, Anthropic, HuggingFace, OpenRouter)
- Context-aware prompt construction for RAG
- Graceful degradation to mock responses when LLMs unavailable
- Configurable through environment variables

### Evaluation
- RAGAS metrics (faithfulness, relevance, precision, recall)
- Dataset-driven testing with progress tracking
- Sample-level and aggregate metrics

### Web UI (Optional)
- Interactive web interface with real-time updates
- **WebSocket-based progress tracking** for ingestion and evaluation
- **Multiple dataset support** with sources tracking
- Real-time streaming via SocketIO
- 10+ feature tabs

## Quick Start

### 1. Install Dependencies

```bash
pip install -e .
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your credentials
```

### 3. Run Tests

```bash
pytest tests/ -v
```

### 4. Start Web Server (Optional)

```bash
python server.py
# Access at http://localhost:5000
```

## Configuration

Edit `pyproject.toml` or use environment variables:

| Setting | Default | Description |
|---------|---------|-------------|
| `chunk_size` | 600 | Target chunk size in characters |
| `overlap` | 100 | Overlap between chunks |
| `chunk_method` | recursive | Chunking method (recursive/semantic) |
| `embedding_provider` | huggingface | Embedding provider (huggingface/openrouter) |
| `reranker_model` | cross-encoder/ms-marco-MiniLM-L-6-v2 | Reranking model |
| `vector_db.provider` | chroma | Vector database provider |
| `vector_db.collection_name` | documents | Collection name |
| `vector_db.persistent` | true | Use persistent storage |

## API Usage

```python
from src.application.rag_pipeline import RAGPipeline

# Initialize pipeline
pipeline = RAGPipeline(config={
    "chunk_size": 600,
    "overlap": 100
})

# Ingest documents from file
result = pipeline.ingest_documents(["document.txt"])
print(f"Ingested {len(result.documents)} documents")

# Ingest from HuggingFace dataset
result = pipeline.ingest_documents(["imdb"])
print(f"Ingested {len(result.documents)} documents from imdb")

# Query with retrieval and LLM answer generation
answer = pipeline.answer_query(query="What is RAG?", k=5, top_k=3)
print(answer.answer)
print("Sources:", answer.sources)

# Evaluate on dataset
metrics = pipeline.evaluate_on_dataset("imdb", num_samples=10)
print(f"Average faithfulness: {metrics['avg_faithfulness']}")
```

## Test Results

All 22 tests pass:

| Test Suite | Tests | Status |
|------------|-------|--------|
| Embedding | 9 | ✅ Pass |
| Ingestion | 5 | ✅ Pass |
| Pipeline | 3 | ✅ Pass |
| Retrieval | 5 | ✅ Pass |

## Architecture

- **Domain Layer**: Pure business logic, no external dependencies
- **Application Layer**: Use cases and orchestration
- **Services Layer**: External service integrations
- **Infrastructure Layer**: Concrete implementations (DB, embeddings)

### Key Design Patterns
- **Clean Architecture**: Strict layer separation
- **Dependency Inversion**: Abstractions over implementations
- **Service Abstraction**: Pluggable providers for embeddings, retrieval
- **Consumer-Producer Pattern**: Progress tracking with queue-based communication

## Dependencies

- `langchain`, `langgraph` - LLM integration
- `chromadb` - Vector database
- `sentence-transformers` - Embedding models (all-MiniLM-L6-v2)
- `datasets`, `pandas`, `pyarrow` - Data processing
- `ragas` - Evaluation metrics
- `pytest` - Testing
- `flask`, `flask-cors`, `flask-socketio` - Web server
- `openai`, `anthropic` - LLM provider libraries (optional)

## Development

```bash
# Run tests
pytest tests/ -v

# Type checking
mypy src/

# Linting
ruff check .

# Format code
black src/ tests/
```

## Documentation

- [Project Details](docs/project-details.md) - Architecture and phases
- [Implementation Complete](docs/implementation-complete.md) - What was built
- [Setup Instructions](docs/setup-instructions.md) - Detailed setup guide
- [UI Documentation](README_UI.md) - Web UI features and API

## Recent Updates

- **LLM Answer Generation**: Integrated multi-provider LLM support for generating answers from retrieved documents
- **Multi-dataset support**: Track multiple datasets in same database via `sources` metadata list
- **Semantic chunking**: Context-aware text splitting using sentence embeddings
- **Real-time progress tracking**: WebSocket-based progress updates via consumer-producer pattern
- **Embedding dimension validation**: Automatic collection recreation on mismatch
- **Metadata flattening**: ChromaDB-compatible metadata handling

## License

MIT
