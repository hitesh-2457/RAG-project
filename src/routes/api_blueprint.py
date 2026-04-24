"""API routes blueprint."""
from flask import Blueprint, request, jsonify
from flask_socketio import emit

from ..controllers.rag_controller import RAGController
from ..controllers.dataset_controller import DatasetController
from ..controllers.system_controller import SystemController
from ..services.task_service import TaskService
from ..application.rag_pipeline import RAGPipeline
from ..infra.progress_manager import progress_manager

# Create blueprint
api_bp = Blueprint('api', __name__)

# Global instances (these will be initialized in the main app)
rag_controller = None
dataset_controller = None
system_controller = None
task_service = None

def init_controllers(pipeline: RAGPipeline, pipeline_manager):
    """Initialize controllers with pipeline instance."""
    global rag_controller, dataset_controller, system_controller, task_service

    rag_controller = RAGController(pipeline)
    dataset_controller = DatasetController(pipeline)
    system_controller = SystemController(pipeline, pipeline_manager)
    task_service = TaskService()

@api_bp.route('/')
def index():
    """Main UI page."""
    from flask import render_template
    return render_template('index.html')

@api_bp.route('/api/health')
def health_check():
    """Health check endpoint with detailed status."""
    if system_controller is None:
        return jsonify({"error": "Controllers not initialized"}), 500

    return jsonify(system_controller.get_health_status())

@api_bp.route('/api/datasets/embedded')
def get_embedded_datasets():
    """Get list of datasets that have been embedded in the database."""
    if system_controller is None:
        return jsonify({"error": "Controllers not initialized"}), 500

    return jsonify(system_controller.get_embedded_datasets())

@api_bp.route('/api/config')
def get_config_endpoint():
    """Get current pipeline configuration."""
    if system_controller is None:
        return jsonify({"error": "Controllers not initialized"}), 500

    return jsonify(system_controller.get_config())

@api_bp.route('/api/ingest', methods=['POST'])
def ingest_documents():
    """Ingest documents from sources."""
    if rag_controller is None:
        return jsonify({"error": "Controllers not initialized"}), 500

    try:
        data = request.get_json() or {}
        sources = data.get('sources', [])
        metadata = data.get('metadata', {})
        progress_id = data.get('progress_id', None)

        if not sources:
            return jsonify({"error": "No sources provided"}), 400

        # Create progress entry and start consumer thread
        if progress_id:
            progress_manager.create_progress(
                progress_id,
                stage="idle",
                message="Starting...",
                progress=0
            )
            # Pass a wrapper that handles the emit properly
            def progress_update_callback(update):
                """Callback to update progress from consumer."""
                progress_manager.update_progress(
                    update.progress_id,
                    stage=update.stage,
                    message=update.message,
                    progress=update.progress,
                    metadata=update.metadata,
                    batch_stats=update.batch_stats,
                    from_consumer=True  # Avoid feedback loop
                )
            progress_manager.start_producer_consumer(progress_id, progress_update_callback, emit)

        result = rag_controller.ingest_documents(sources, progress_id, metadata)
        return jsonify(result)
    except Exception as e:
        if progress_id:
            progress_manager.update_progress(
                progress_id,
                stage="error",
                message=str(e),
                progress=0
            )
        return jsonify({"error": str(e)}), 500

@api_bp.route('/api/progress/<progress_id>', methods=['GET'])
def get_progress(progress_id):
    """Get training progress for a specific progress ID."""
    progress = progress_manager.get_progress(progress_id)
    if progress:
        return jsonify({
            "stage": progress.stage,
            "message": progress.message,
            "progress": progress.progress,
            "timestamp": progress.timestamp,
            **progress.metadata
        })
    return jsonify({
        "stage": "idle",
        "message": "No training in progress",
        "progress": 0,
        "timestamp": time.time()
    })

@api_bp.route('/api/chunk', methods=['POST'])
def chunk_documents():
    """Chunk ingested documents."""
    if rag_controller is None:
        return jsonify({"error": "Controllers not initialized"}), 500

    try:
        data = request.get_json() or {}
        documents = data.get('documents', [])

        if not documents:
            return jsonify({"error": "No documents provided"}), 400

        result = rag_controller.chunk_documents(documents)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@api_bp.route('/api/embed', methods=['POST'])
def embed_documents():
    """Generate embeddings for documents."""
    if rag_controller is None:
        return jsonify({"error": "Controllers not initialized"}), 500

    try:
        data = request.get_json() or {}
        chunks = data.get('chunks', [])

        if not chunks:
            return jsonify({"error": "No chunks provided"}), 400

        result = rag_controller.embed_documents(chunks)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@api_bp.route('/api/store', methods=['POST'])
def store_embeddings():
    """Store embeddings in vector database."""
    if rag_controller is None:
        return jsonify({"error": "Controllers not initialized"}), 500

    try:
        data = request.get_json() or {}
        chunks = data.get('chunks', [])

        if not chunks:
            return jsonify({"error": "No chunks provided"}), 400

        result = rag_controller.store_embeddings(chunks)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@api_bp.route('/api/retrieve', methods=['POST'])
def retrieve_documents():
    """Retrieve documents based on query."""
    if rag_controller is None:
        return jsonify({"error": "Controllers not initialized"}), 500

    try:
        data = request.get_json() or {}
        query = data.get('query', '')
        k = data.get('k', 10)

        if not query:
            return jsonify({"error": "Query is required"}), 400

        result = rag_controller.retrieve_documents(query, k)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@api_bp.route('/api/rerank', methods=['POST'])
def rerank_documents():
    """Rerank documents using cross-encoder."""
    if rag_controller is None:
        return jsonify({"error": "Controllers not initialized"}), 500

    try:
        data = request.get_json() or {}
        query = data.get('query', '')
        documents = data.get('documents', [])
        top_k = data.get('top_k', 10)

        if not query or not documents:
            return jsonify({"error": "Query and documents are required"}), 400

        result = rag_controller.rerank_documents(query, documents, top_k)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@api_bp.route('/api/evaluate', methods=['POST'])
def evaluate():
    """Evaluate RAG performance."""
    if rag_controller is None:
        return jsonify({"error": "Controllers not initialized"}), 500

    try:
        data = request.get_json() or {}
        dataset_name = data.get('dataset_name', '')
        num_samples = data.get('num_samples', 10)
        progress_id = data.get('progress_id', None)

        if not dataset_name:
            return jsonify({"error": "Dataset name is required"}), 400

        # Create progress entry and start consumer thread
        if progress_id:
            progress_manager.create_progress(
                progress_id,
                stage="idle",
                message="Starting...",
                progress=0
            )
            def progress_update_callback(update):
                """Callback to update progress from consumer."""
                progress_manager.update_progress(
                    update.progress_id,
                    stage=update.stage,
                    message=update.message,
                    progress=update.progress,
                    metadata=update.metadata,
                    batch_stats=update.batch_stats,
                    from_consumer=True  # Avoid feedback loop
                )
            progress_manager.start_producer_consumer(progress_id, progress_update_callback, emit)

        result = rag_controller.evaluate(dataset_name, num_samples, progress_id)
        return jsonify(result)
    except Exception as e:
        if progress_id:
            progress_manager.update_progress(
                progress_id,
                stage="error",
                message=str(e),
                progress=0
            )
        return jsonify({"error": str(e)}), 500

@api_bp.route('/api/answer', methods=['POST'])
def answer_query():
    """Complete RAG pipeline for a single query."""
    if rag_controller is None:
        return jsonify({"error": "Controllers not initialized"}), 500

    try:
        data = request.get_json() or {}
        query = data.get('query', '')
        k = data.get('k', 10)
        top_k = data.get('top_k', 10)

        if not query:
            return jsonify({"error": "Query is required"}), 400

        result = rag_controller.answer_query(query, k, top_k)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@api_bp.route('/api/dataset/load', methods=['POST'])
def load_dataset():
    """Load a dataset for evaluation."""
    if dataset_controller is None:
        return jsonify({"error": "Controllers not initialized"}), 500

    try:
        data = request.get_json() or {}
        dataset_source = data.get('dataset_source', '')
        dataset_config = data.get('dataset_config', {})

        if not dataset_source:
            return jsonify({"error": "Dataset source is required"}), 400

        result = dataset_controller.load_dataset(dataset_source, dataset_config)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@api_bp.route('/api/dataset/splits')
def get_dataset_splits():
    """Get dataset splits information."""
    if dataset_controller is None:
        return jsonify({"error": "Controllers not initialized"}), 500

    try:
        result = dataset_controller.get_dataset_splits()
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@api_bp.route('/api/dataset/samples', methods=['POST'])
def get_dataset_samples():
    """Get sample data from the loaded dataset."""
    if dataset_controller is None:
        return jsonify({"error": "Controllers not initialized"}), 500

    try:
        data = request.get_json() or {}
        num_samples = data.get('num_samples', 5)
        offset = data.get('offset', 0)

        result = dataset_controller.get_dataset_samples(num_samples, offset)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@api_bp.route('/api/pipeline/initialize', methods=['POST'])
def initialize_pipeline():
    """Initialize the pipeline with optional config."""
    if system_controller is None:
        return jsonify({"error": "Controllers not initialized"}), 500

    try:
        data = request.get_json() or {}
        config_dict = data.get('config', None)

        result = system_controller.initialize_pipeline(config_dict)

        if result.get('status') == 'success':
            return jsonify(result)
        else:
            return jsonify(result), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@api_bp.route('/api/database/reset', methods=['POST'])
def reset_database():
    """Reset the vector database."""
    if system_controller is None:
        return jsonify({"error": "Controllers not initialized"}), 500

    try:
        result = system_controller.reset_database()

        if result.get('status') == 'success':
            return jsonify(result)
        else:
            return jsonify(result), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@api_bp.route('/api/stop/<progress_id>', methods=['POST'])
def stop_training(progress_id):
    """Gracefully stop a training operation using cancellation token."""
    if system_controller is None:
        return jsonify({"error": "Controllers not initialized"}), 500

    try:
        result = system_controller.stop_training(progress_id)

        if result.get('status') == 'success':
            return jsonify(result)
        else:
            return jsonify(result), 404
    except Exception as e:
        return jsonify({"error": str(e)}), 500