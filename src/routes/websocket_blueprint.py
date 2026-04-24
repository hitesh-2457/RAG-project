"""WebSocket routes blueprint."""
from flask_socketio import SocketIO, emit

from ..controllers.rag_controller import RAGController
from ..application.rag_pipeline import RAGPipeline

# Global instances (these will be initialized in the main app)
socketio = None
rag_controller = None

def init_websocket(socketio_instance, pipeline: RAGPipeline):
    """Initialize WebSocket handlers with instances."""
    global socketio, rag_controller
    socketio = socketio_instance
    rag_controller = RAGController(pipeline) if pipeline else None

    # Register event handlers
    socketio.on_event('connect', handle_connect)
    socketio.on_event('disconnect', handle_disconnect)
    socketio.on_event('stream_query', handle_stream_query)

def handle_connect():
    """Handle WebSocket connection."""
    emit('status', {'message': 'Connected to RAG server'})

def handle_disconnect():
    """Handle WebSocket disconnection."""
    from ..logging_config import get_logger
    logger = get_logger(__name__)
    logger.info('Client disconnected')

def handle_stream_query(data):
    """Stream query results in real-time."""
    if rag_controller is None:
        emit('stream_error', {'error': 'Controllers not initialized'})
        return

    query = data.get('query', '')
    k = data.get('k', 10)

    if not query:
        emit('stream_error', {'error': 'Query is required'})
        return

    # Stream the retrieval process
    emit('stream_status', {'stage': 'retrieving', 'message': 'Retrieving documents...'})

    try:
        retrieved = rag_controller.retrieve_documents(query, k)
        if 'error' in retrieved:
            emit('stream_error', {'error': retrieved['error']})
            return

        emit('stream_status', {'stage': 'reranking', 'message': 'Reranking documents...'})

        # Extract documents for reranking
        documents = retrieved.get('results', [])
        reranked = rag_controller.rerank_documents(query, documents, k)
        if 'error' in reranked:
            emit('stream_error', {'error': reranked['error']})
            return

        emit('stream_status', {'stage': 'complete', 'message': 'Complete'})

        emit('stream_results', {
            'query': query,
            'results': reranked.get('reranked', [])
        })
    except Exception as e:
        from ..logging_config import get_logger
        logger = get_logger(__name__)
        logger.error(f"Stream query error: {e}", exc_info=True)
        emit('stream_error', {'error': str(e)})