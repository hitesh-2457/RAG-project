# RAG Application - Interactive UI

A comprehensive web-based user interface for the RAG (Retrieval-Augmented Generation) application, providing visual access to all features including document ingestion, chunking, embedding, retrieval, reranking, evaluation, and real-time streaming.

## Features

### 📄 Ingest Documents
- Ingest documents from multiple sources (URLs, file paths, HuggingFace datasets)
- Configure metadata for each ingestion
- View ingestion status and document details
- **Multi-dataset support**: Track multiple datasets in the same database

### ✂️ Chunk Documents  
- Split documents into manageable chunks
- Configure chunk size and overlap
- **Semantic chunking** option for context-aware splitting
- View chunk details and document mapping

### 🔮 Embed Documents
- Generate embeddings for text chunks
- Support for multiple embedding providers (HuggingFace, OpenRouter)
- View model information and embedding dimensions
- **Batch processing** with parallel embedding generation

### 💾 Store Embeddings
- Store embeddings in vector database (ChromaDB, Weaviate, etc.)
- Batch processing support
- Track storage status
- **Embedding dimension validation** with automatic collection recreation

### 🔍 Retrieve Documents
- Query vector database with natural language
- Configure number of results (k)
- View retrieved documents with scores and metadata
- **Dataset filtering** via metadata

### 🔄 Rerank Documents
- Cross-encoder reranking for improved relevance
- Configure top-k results
- View reranked documents with scores

### 📊 Evaluate RAG Performance
- Evaluate on standard datasets (e.g., ParseBench, IMDb, SQuAD)
- View accuracy, F1 scores, and other metrics
- Progress visualization with bar charts
- **Real-time progress updates** via WebSocket

### ❓ Complete RAG Pipeline
- End-to-end query processing
- Automatic retrieval, reranking, and answer generation
- View full pipeline results with sources

### 📡 Stream Results
- Real-time streaming of query results
- WebSocket-based updates
- View processing stages in real-time

### 📊 Dataset Management
- Load datasets from various sources
- Configure dataset splits (train/validation/test)
- View dataset information and statistics
- **Multi-dataset tracking** with sources list

## Quick Start

### Prerequisites
- Python 3.9+
- All RAG project dependencies installed
- Environment variables configured (see below)

### Installation

1. Install the RAG project:
```bash
pip install -e .
```

2. Set up environment variables:
```bash
# Create .env file
cp .env.example .env
# Edit .env with your credentials
```

3. Run the server:
```bash
python server.py
```

4. Access the UI:
```
http://localhost:5000
```

## Configuration

### Environment Variables

```bash
# Embedding Provider Selection
EMBEDDING_PROVIDER=huggingface  # or: openrouter

# HuggingFace Configuration
HF_TOKEN=your_hf_token
HF_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# OpenRouter Configuration (if using openrouter)
OPENROUTER_API_KEY=your_openrouter_key
OPENROUTER_EMBEDDING_MODEL=nvidia/llama-nemotron-embed-vl-1b-v2:free

# Server Configuration
SERVER_HOST=0.0.0.0
SERVER_PORT=5000
SERVER_DEBUG=true

# CORS Configuration
CORS_ORIGINS=*
```

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/ingest` | POST | Ingest documents from sources |
| `/api/chunk` | POST | Chunk documents into manageable pieces |
| `/api/embed` | POST | Generate embeddings for text chunks |
| `/api/store` | POST | Store embeddings in vector database |
| `/api/retrieve` | POST | Retrieve documents based on query |
| `/api/rerank` | POST | Rerank documents using cross-encoder |
| `/api/evaluate` | POST | Evaluate RAG performance on dataset |
| `/api/answer` | POST | Complete RAG pipeline for single query |
| `/api/dataset/load` | POST | Load dataset for evaluation |
| `/api/dataset/splits` | GET | Get dataset split information |
| `/api/dataset/samples` | POST | Get sample data from loaded dataset |
| `/api/datasets/embedded` | GET | Get list of embedded datasets |
| `/api/health` | GET | Health check and pipeline status |
| `/api/config` | GET | Get current pipeline configuration |
| `/api/database/reset` | POST | Reset the vector database |

### WebSocket Events

| Event | Direction | Description |
|-------|-----------|-------------|
| `stream_query` | Client → Server | Start streaming query results |
| `stream_status` | Server → Client | Streaming processing status |
| `stream_results` | Server → Client | Streaming query results |
| `stream_error` | Server → Client | Streaming error information |
| `progress_update` | Server → Client | Progress updates for ingestion/evaluation |

## UI Components

### Header
- Connection status indicator
- Real-time status updates
- System health monitoring

### Navigation Tabs
- Horizontal tab navigation for all features
- Responsive design for different screen sizes
- Active tab highlighting

### Forms and Inputs
- Rich text areas for multi-line inputs
- JSON validation for structured data
- Real-time feedback and error messages
- Auto-complete and placeholder text

### Results Display
- Card-based layout for results
- Color-coded status indicators
- Scrollable lists for large datasets
- Interactive elements with hover states

### Visualizations
- Metric cards with large values
- Progress bars for accuracy metrics
- Stream log with timestamp-style entries
- Responsive grid layouts

### Dataset Management
- **Embedded datasets display**: Shows all datasets in the database
- **Sources tracking**: Lists all document sources for each dataset
- **Multi-dataset support**: View and manage multiple datasets

## Integration with RAG Pipeline

The UI integrates seamlessly with the existing RAG pipeline:

1. **Document Ingestion**: Uses `RAGPipeline.ingest_documents()`
2. **Chunking**: Uses `RAGPipeline.chunk_documents()` or `RAGPipeline.chunker.chunk_batch()`
3. **Embedding**: Uses `RAGPipeline.embedding_service.generate_batch_embeddings()`
4. **Storage**: Uses `RAGPipeline.store_embeddings()` or `RAGPipeline.ingest_batch()`
5. **Retrieval**: Uses `RAGPipeline.retrieve()`
6. **Reranking**: Uses `RAGPipeline.rerank()`
7. **Evaluation**: Uses `RAGPipeline.evaluate_on_dataset()`
8. **Answer Generation**: Uses `RAGPipeline.answer_query()`

## Progress Tracking

The UI provides real-time progress updates for long-running operations:

- **Ingestion**: Loading dataset → Chunking → Embedding → Storing
- **Evaluation**: Loading dataset → Generating queries → Evaluating samples

Progress is tracked via the consumer-producer pattern with queue-based communication.

## Development

### Running Tests
```bash
pytest tests/ -v
```

### Code Formatting
```bash
black .
isort .
```

### Type Checking
```bash
mypy src/
```

### Linting
```bash
ruff check .
```

## Troubleshooting

### Connection Issues
- Ensure the RAG pipeline is initialized
- Check server logs for errors
- Verify environment variables are set

### API Errors
- Check request payload format
- Verify required parameters are provided
- Review server logs for detailed error messages

### Performance Issues
- Reduce batch sizes for large datasets
- Enable caching for embeddings
- Use streaming for real-time queries

### Embedded Datasets Not Showing
- Ensure documents were ingested with proper metadata
- Check that `source` field is set in document metadata
- Verify ChromaDB collection has metadata

## Future Enhancements

- [ ] User authentication and session management
- [ ] Advanced filtering and search options
- [ ] Dataset versioning and history
- [ ] Model performance comparisons
- [ ] Custom dashboard widgets
- [ ] Export results to various formats (CSV, JSON, PDF)
- [ ] Multi-user collaboration support
- [ ] Automated testing and CI/CD integration

## Test Status

All 22 tests pass:
- Embedding tests: 9/9 ✅
- Ingestion tests: 5/5 ✅
- Pipeline tests: 3/3 ✅
- Retrieval tests: 5/5 ✅

## Recent Updates

- **Multi-dataset support**: Track multiple datasets in same database via `sources` metadata list
- **Semantic chunking**: Context-aware text splitting using sentence embeddings
- **Real-time progress tracking**: WebSocket-based progress updates via consumer-producer pattern
- **Embedding dimension validation**: Automatic collection recreation on mismatch
- **Metadata flattening**: ChromaDB-compatible metadata handling
