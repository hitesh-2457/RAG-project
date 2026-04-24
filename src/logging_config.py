"""Logging configuration for RAG Application."""
import logging
import logging.config
import os
from typing import Optional
from datetime import datetime

from .config import LoggingConfig


class RequestIdFilter(logging.Filter):
    """Filter that adds request ID to log records."""

    def filter(self, record):
        record.request_id = getattr(record, 'request_id', '-')
        return True


class TimestampFormatter(logging.Formatter):
    """Custom formatter with configurable timestamp format."""

    def formatTime(self, record, datefmt=None):
        ct = self.converter(record.created)
        if datefmt:
            return datetime.fromtimestamp(record.created).strftime(datefmt)
        return datetime.fromtimestamp(record.created).strftime("%Y-%m-%d %H:%M:%S")


def setup_logging(config: LoggingConfig = None) -> logging.Logger:
    """
    Setup logging configuration.

    Args:
        config: LoggingConfig instance (uses env if not provided)

    Returns:
        Configured logger instance
    """
    if config is None:
        config = LoggingConfig.from_env()

    log_level = getattr(logging, config.level.upper(), logging.INFO)

    # Base logging configuration
    log_config = {
        "version": 1,
        "disable_existing_loggers": False,
        "filters": {
            "request_id": {
                "()": "src.logging_config.RequestIdFilter"
            }
        },
        "formatters": {
            "standard": {
                "format": config.format,
                "datefmt": "%Y-%m-%d %H:%M:%S"
            },
            "detailed": {
                "format": "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s",
                "datefmt": "%Y-%m-%d %H:%M:%S"
            }
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "level": log_level,
                "formatter": "standard",
                "stream": "ext://sys.stdout"
            }
        },
        "root": {
            "level": log_level,
            "handlers": ["console"]
        }
    }

    # Add file handler if log file is configured
    if config.file_path:
        log_config["handlers"]["file"] = {
            "class": "logging.handlers.RotatingFileHandler",
            "level": log_level,
            "formatter": "detailed",
            "filename": config.file_path,
            "maxBytes": config.max_bytes,
            "backupCount": config.backup_count,
            "encoding": "utf8"
        }
        log_config["root"]["handlers"].append("file")
    else:
        # Default to server.log in the project directory
        default_log_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'server.log')
        log_config["handlers"]["file"] = {
            "class": "logging.handlers.RotatingFileHandler",
            "level": log_level,
            "formatter": "detailed",
            "filename": default_log_path,
            "maxBytes": config.max_bytes,
            "backupCount": config.backup_count,
            "encoding": "utf8"
        }
        log_config["root"]["handlers"].append("file")

    logging.config.dictConfig(log_config)

    return logging.getLogger("rag_app")


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance with the given name.

    Args:
        name: Logger name (usually __name__)

    Returns:
        Logger instance
    """
    return logging.getLogger(f"rag_app.{name}")


def log_request(func):
    """Decorator to log function calls with request context."""

    def wrapper(*args, **kwargs):
        logger = get_logger(func.__module__)
        logger.debug(f"Entering {func.__name__}")
        try:
            result = func(*args, **kwargs)
            logger.debug(f"Exiting {func.__name__}")
            return result
        except Exception as e:
            logger.error(f"Error in {func.__name__}: {e}", exc_info=True)
            raise

    return wrapper


class RAGLogger:
    """Centralized logger for RAG application."""

    def __init__(self, name: str = "rag_app"):
        self.logger = get_logger(name)

    def info(self, message: str, **kwargs):
        """Log info message with optional context."""
        self.logger.info(message, extra={"context": kwargs})

    def error(self, message: str, **kwargs):
        """Log error message with optional context."""
        self.logger.error(message, extra={"context": kwargs})

    def warning(self, message: str, **kwargs):
        """Log warning message with optional context."""
        self.logger.warning(message, extra={"context": kwargs})

    def debug(self, message: str, **kwargs):
        """Log debug message with optional context."""
        self.logger.debug(message, extra={"context": kwargs})

    def pipeline_start(self, pipeline_type: str, config: dict):
        """Log pipeline start event."""
        self.logger.info(
            f"Pipeline started: {pipeline_type}",
            extra={"pipeline_type": pipeline_type, "config": config}
        )

    def pipeline_end(self, pipeline_type: str, duration_ms: float, results: dict):
        """Log pipeline end event."""
        self.logger.info(
            f"Pipeline completed: {pipeline_type}",
            extra={"pipeline_type": pipeline_type, "duration_ms": duration_ms, "results": results}
        )

    def embedding_generated(self, provider: str, model: str, text_length: int):
        """Log embedding generation event."""
        self.logger.debug(
            "Embedding generated",
            extra={"provider": provider, "model": model, "text_length": text_length}
        )

    def retrieval_performed(self, query: str, k: int, results_count: int):
        """Log retrieval event."""
        self.logger.debug(
            "Retrieval performed",
            extra={"query": query, "k": k, "results_count": results_count}
        )

    def error_with_context(self, error: Exception, context: dict):
        """Log error with additional context."""
        self.logger.error(
            str(error),
            extra={"context": context, "error_type": type(error).__name__}
        )


# Global logger instance
_global_logger: Optional[RAGLogger] = None


def get_global_logger() -> RAGLogger:
    """Get or create the global logger instance."""
    global _global_logger
    if _global_logger is None:
        _global_logger = RAGLogger()
    return _global_logger
