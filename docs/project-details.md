# Project Details: Production RAG Application

## Overview
This project implements a Production RAG (Retrieval-Augmented Generation) Application following Clean Architecture principles.

## Architecture
- **Clean Architecture**: Domain logic isolated from infrastructure
- **Layers**: domain, infra, application, services
- **Design Patterns**: Service abstraction, repository pattern, dependency inversion, consumer-producer pattern

## Phases
1. **Phase 1**: Ingestion, chunking (500-800 tokens with 100 overlap), embedding storage, retrieval
2. **Phase 2**: Hybrid retrieval (BM25 + vector search), cross-encoder reranking, citation enforcement
3. **Phase 3**: CI-gated evaluation with golden set

## Key Components
- **Ingestion Service**: Document ingestion and chunking with semantic-aware splitting
- **Vector Database**: ChromaDB integration with persistent storage
- **Retrieval Pipeline**: Hybrid search with cross-encoder reranking
- **LLM Answer Generation**: Multi-provider LLM integration for context-aware answer generation
- **Citation Enforcement**: Source tracking and attribution
- **Evaluation Framework**: RAGAS metrics and dataset-driven testing
- **Progress Tracking**: Real-time WebSocket-based progress updates

## Dependencies
- langchain, langgraph
- chromadb, weaviate-client
- sentence-transformers, cross-encoder, rank-bm25, ragas
- datasets, pandas, pyarrow
- pytest for testing
- flask, flask-socketio for web UI
- openai, anthropic for LLM providers (optional)

## Configuration
- Environment-based for API keys and service URLs
- Feature flags for A/B testing
- Structured logging and health checks
- Batch processing with configurable batch sizes

## Development Status
✅ **Phase 1 Complete**: Full implementation with all tests passing (22/22)
✅ **Phase 2 Complete**: Hybrid retrieval and cross-encoder reranking implemented
✅ **Phase 3 Complete**: Evaluation framework with RAGAS metrics

## Current Status
The project is fully implemented and tested with:
- 22 passing tests across all layers
- Clean Architecture compliance
- Full type hints and validation
- Production-ready configuration system
- Real-time progress tracking via WebSocket
- Multi-dataset support with metadata tracking

## Recent Updates

### LLM Answer Generation
- Integrated multi-provider LLM support for generating answers from retrieved documents
- Supports OpenAI, Anthropic, HuggingFace, and OpenRouter providers
- Graceful degradation to mock responses when LLMs are unavailable
- Context-aware prompt construction for improved RAG performance

### Multi-dataset Support
- Documents can now be ingested from multiple datasets into the same database
- Each document tracks its source(s) in the `sources` metadata list
- The UI displays all embedded datasets via `/api/datasets/embedded` endpoint

### Semantic Chunking
- Added semantic chunker using sentence-transformers for context-aware text splitting
- Groups sentences based on semantic similarity rather than fixed character counts
- Configurable similarity threshold and max sentences per chunk

### Real-time Progress Tracking
- Consumer-producer pattern for progress updates
- Queue-based communication between background tasks and UI
- WebSocket events for real-time progress updates

### Embedding Dimension Validation
- Automatic detection of embedding dimension mismatches
- Collection recreation when dimension changes
- Prevents storage errors from dimension mismatches

### Metadata Flattening
- ChromaDB-compatible metadata handling
- Converts nested structures to string representations
- Supports primitive types (str, int, float, bool, None) and lists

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
│   │   ├── embedding/       # Embedding providers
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
├── templates/               # HTML templates for web UI
├── server.py                # Flask web server (optional UI)
├── requirements.txt         # Python dependencies
├── pyproject.toml           # Project configuration
└── .env.example             # Environment variable template
```
