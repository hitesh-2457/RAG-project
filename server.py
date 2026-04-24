"""Flask server for RAG Application UI."""
import os
import sys

# Ensure src is in the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from flask import Flask
from flask_cors import CORS
from flask_socketio import SocketIO

# Import configuration
from src.config import RAGConfig, get_config, validate_config
from src.logging_config import setup_logging, get_logger

# Import pipeline
from src.application.rag_pipeline import RAGPipeline

# Import blueprints
from src.routes.api_blueprint import api_bp, init_controllers as init_api_controllers
from src.routes.websocket_blueprint import init_websocket
from src.routes.health_blueprint import health_bp, init_health_controller

# Initialize logger first
logger = setup_logging()
app_logger = get_logger(__name__)


class PipelineManager:
    """Manages RAG pipeline lifecycle with proper dependency injection."""

    def __init__(self):
        self._pipeline = None
        self._config = None

    def initialize(self, config: RAGConfig = None) -> bool:
        """
        Initialize the RAG pipeline.

        Args:
            config: RAGConfig instance (uses env if not provided)

        Returns:
            Success status
        """
        try:
            if config is None:
                config = get_config()

            validate_config(config)

            # Create pipeline config from RAGConfig
            pipeline_config = config.to_dict()

            self._pipeline = RAGPipeline(pipeline_config)
            self._config = config

            # Connect to vector database
            try:
                self._pipeline.vector_db.connect()
                self._pipeline.vector_db.create_collection()

                # Check and fix embedding dimension if needed
                # Use the embedding model's dimension - MiniLM is 384
                expected_dim = 384  # sentence-transformers/all-MiniLM-L6-v2

                if self._pipeline.vector_db.check_and_fix_dimension(expected_dim):
                    app_logger.info(f"Vector database collection recreated with correct dimension: {expected_dim}")
                else:
                    app_logger.info(f"Vector database connected successfully with dimension: {expected_dim}")
            except Exception as e:
                app_logger.warning(f"Failed to connect to vector database: {e}")

            app_logger.info("RAG Pipeline initialized successfully")
            return True

        except Exception as e:
            app_logger.error(f"Failed to initialize pipeline: {e}", exc_info=True)
            self._pipeline = None
            return False

    @property
    def pipeline(self) -> RAGPipeline:
        """Get the pipeline instance."""
        if self._pipeline is None:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")
        return self._pipeline

    @property
    def is_ready(self) -> bool:
        """Check if pipeline is ready."""
        return self._pipeline is not None

    def reset(self) -> None:
        """Reset the pipeline."""
        self._pipeline = None
        self._config = None
        app_logger.info("Pipeline reset")


# Create pipeline manager (singleton-like)
pipeline_manager = PipelineManager()

# Initialize Flask app
app = Flask(__name__, static_folder='static', template_folder='templates')
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'rag-secret-key')
# Disable template caching for development
app.config['TEMPLATES_AUTO_RELOAD'] = True
app.config['MAX_CONTENT_LENGTH'] = int(os.environ.get('MAX_CONTENT_LENGTH', 16 * 1024 * 1024))
CORS(app, resources={r"/*": {"origins": os.environ.get("CORS_ORIGINS", "*").split(",")}})

# Initialize SocketIO
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Register blueprints
app.register_blueprint(api_bp)
app.register_blueprint(health_bp, url_prefix='/system')

# Auto-initialize pipeline on server startup
try:
    pipeline_manager.initialize()
    app_logger.info("Pipeline auto-initialized on server startup")

    # Initialize controllers with pipeline instance
    init_api_controllers(pipeline_manager.pipeline, pipeline_manager)
    init_health_controller(pipeline_manager.pipeline)
    init_websocket(socketio, pipeline_manager.pipeline)
except Exception as e:
    app_logger.warning(f"Failed to auto-initialize pipeline: {e}")


if __name__ == '__main__':
    # Initialize pipeline on startup
    config = None
    try:
        config = get_config()
        if pipeline_manager.initialize(config):
            app_logger.info("RAG Pipeline initialized successfully on startup")

            # Re-initialize controllers with pipeline instance
            init_api_controllers(pipeline_manager.pipeline, pipeline_manager)
            init_health_controller(pipeline_manager.pipeline)
            init_websocket(socketio, pipeline_manager.pipeline)
        else:
            app_logger.warning("Failed to initialize RAG Pipeline on startup")
    except Exception as e:
        app_logger.error(f"Failed to initialize pipeline on startup: {e}", exc_info=True)

    # Run server
    socketio.run(
        app,
        host=os.environ.get('SERVER_HOST', '0.0.0.0'),
        port=int(os.environ.get('SERVER_PORT', '5000')),
        debug=os.environ.get('SERVER_DEBUG', 'true').lower() == 'true',
        allow_unsafe_werkzeug=True
    )