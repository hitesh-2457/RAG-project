"""Progress tracking manager for background operations."""
import threading
import queue
from typing import Dict, Any, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum


class ProgressStage(Enum):
    """Stages of progress tracking."""
    IDLE = "idle"
    LOADING = "loading_dataset"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    STORE = "storing"
    COMPLETE = "complete"
    ERROR = "error"
    CANCELLED = "cancelled"


@dataclass
class ProgressUpdate:
    """A single progress update from a worker."""
    progress_id: str
    stage: str
    message: str
    progress: int
    timestamp: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    batch_stats: Dict[str, Any] = field(default_factory=dict)  # Stats from batch processing


@dataclass
class ProgressInfo:
    """Information about a progress-tracked operation."""
    stage: str
    message: str
    progress: int
    timestamp: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    cancelled: bool = False
    cancellation_callback: Optional[Callable] = None
    total_batches: int = 0
    completed_batches: int = 0
    total_chunks: int = 0
    stored_chunks: int = 0
    failed_chunks: int = 0


class ProgressManager:
    """Thread-safe manager for tracking background operation progress."""

    def __init__(self):
        self._progress: Dict[str, ProgressInfo] = {}
        self._update_queue: Dict[str, queue.Queue] = {}  # Queue per progress_id
        self._lock = threading.Lock()
        self._consumers: Dict[str, threading.Thread] = {}  # Consumer threads
        self._consumer_running: Dict[str, threading.Event] = {}  # Stop events

    def create_progress(self, progress_id: str, stage: str, message: str,
                       progress: int = 0, metadata: Dict[str, Any] = None) -> None:
        """Create or update progress for an operation."""
        with self._lock:
            self._progress[progress_id] = ProgressInfo(
                stage=stage,
                message=message,
                progress=progress,
                timestamp=datetime.now(timezone.utc).timestamp(),
                metadata=metadata or {}
            )

    def update_progress(self, progress_id: str, stage: Optional[str] = None,
                       message: Optional[str] = None, progress: Optional[int] = None,
                       metadata: Dict[str, Any] = None, batch_stats: Dict[str, Any] = None,
                       from_consumer: bool = False) -> bool:
        """Update progress for an existing operation, creating if not exists."""
        with self._lock:
            if progress_id not in self._progress:
                # Create new progress entry if it doesn't exist
                self._progress[progress_id] = ProgressInfo(
                    stage=stage or "idle",
                    message=message or "Starting...",
                    progress=progress if progress is not None else 0,
                    timestamp=datetime.now(timezone.utc).timestamp(),
                    metadata=metadata or {}
                )
                return True

            info = self._progress[progress_id]
            self._progress[progress_id] = ProgressInfo(
                stage=stage or info.stage,
                message=message or info.message,
                progress=progress if progress is not None else info.progress,
                timestamp=datetime.now(timezone.utc).timestamp(),
                metadata={**info.metadata, **(metadata or {})},
                cancelled=info.cancelled,
                cancellation_callback=info.cancellation_callback,
                total_batches=info.total_batches,
                completed_batches=info.completed_batches,
                total_chunks=info.total_chunks,
                stored_chunks=info.stored_chunks,
                failed_chunks=info.failed_chunks
            )

            # Produce to queue if available (consumer-producer pattern)
            # Skip queue if from_consumer=True to avoid feedback loop
            if not from_consumer and progress_id in self._update_queue:
                update = ProgressUpdate(
                    progress_id=progress_id,
                    stage=stage or info.stage,
                    message=message or info.message,
                    progress=progress if progress is not None else info.progress,
                    timestamp=datetime.now(timezone.utc).timestamp(),
                    metadata={**info.metadata, **(metadata or {})},
                    batch_stats=batch_stats or {}
                )
                try:
                    self._update_queue[progress_id].put_nowait(update)
                except queue.Full:
                    pass  # Queue full, skip update

            return True

    def set_cancelled(self, progress_id: str, callback: Callable = None) -> bool:
        """Mark an operation as cancelled with an optional callback."""
        with self._lock:
            if progress_id in self._progress:
                info = self._progress[progress_id]
                self._progress[progress_id] = ProgressInfo(
                    stage=info.stage,
                    message=info.message,
                    progress=info.progress,
                    timestamp=datetime.now(timezone.utc).timestamp(),
                    metadata=info.metadata,
                    cancelled=True,
                    cancellation_callback=callback
                )
                return True
            return False

    def is_cancelled(self, progress_id: str) -> bool:
        """Check if an operation has been cancelled."""
        with self._lock:
            info = self._progress.get(progress_id)
            return info.cancelled if info else False

    def get_cancelled_callback(self, progress_id: str) -> Optional[Callable]:
        """Get the cancellation callback for an operation."""
        with self._lock:
            info = self._progress.get(progress_id)
            return info.cancellation_callback if info else None

    def get_progress(self, progress_id: str) -> Optional[ProgressInfo]:
        """Get progress for an operation."""
        with self._lock:
            return self._progress.get(progress_id)

    def get_all_progress(self) -> Dict[str, ProgressInfo]:
        """Get progress for all active operations."""
        with self._lock:
            return dict(self._progress)

    def delete_progress(self, progress_id: str) -> bool:
        """Delete progress for an operation."""
        with self._lock:
            if progress_id in self._progress:
                del self._progress[progress_id]
                return True
            return False

    def get_active_operations(self) -> list:
        """Get list of active (non-complete/error) operations."""
        with self._lock:
            return [
                {
                    "id": pid,
                    "stage": info.stage,
                    "progress": info.progress,
                    "message": info.message,
                    "timestamp": info.timestamp
                }
                for pid, info in self._progress.items()
                if info.stage not in ['complete', 'error', 'idle']
            ]

    def clear_all(self) -> None:
        """Clear all progress tracking data."""
        with self._lock:
            self._progress.clear()

    def start_producer_consumer(self, progress_id: str, update_callback: Callable[[ProgressUpdate], None],
                                socketio_emit: Callable = None) -> None:
        """
        Start a producer-consumer pattern for progress updates.

        Args:
            progress_id: The operation ID
            update_callback: Function to call with each progress update (for internal state updates)
            socketio_emit: Optional SocketIO emit function for real-time UI updates
        """
        with self._lock:
            self._update_queue[progress_id] = queue.Queue(maxsize=100)
            stop_event = threading.Event()
            self._consumer_running[progress_id] = stop_event

            def consumer_loop():
                """Consumer thread - processes updates from queue."""
                while not stop_event.is_set():
                    try:
                        update = self._update_queue[progress_id].get(timeout=0.1)
                        # Call the update callback (updates internal state)
                        # Pass from_consumer=True to avoid feedback loop
                        update_callback(update)
                        # Emit via SocketIO if provided
                        if socketio_emit:
                            try:
                                socketio_emit('progress_update', {
                                    'progress_id': update.progress_id,
                                    'stage': update.stage,
                                    'message': update.message,
                                    'progress': update.progress,
                                    'timestamp': update.timestamp,
                                    'batch_stats': update.batch_stats
                                }, namespace='/')
                            except Exception as e:
                                import logging
                                logging.error(f"Error in SocketIO emit: {e}")
                        self._update_queue[progress_id].task_done()
                    except queue.Empty:
                        continue
                    except Exception as e:
                        import logging
                        logging.error(f"Error in consumer loop: {e}")

            consumer_thread = threading.Thread(target=consumer_loop, daemon=True)
            consumer_thread.start()
            self._consumers[progress_id] = consumer_thread

    def stop_producer_consumer(self, progress_id: str) -> None:
        """Stop the consumer thread for an operation."""
        with self._lock:
            if progress_id in self._consumer_running:
                self._consumer_running[progress_id].set()
            if progress_id in self._consumers:
                self._consumers[progress_id].join(timeout=1.0)
                del self._consumers[progress_id]
            if progress_id in self._consumer_running:
                del self._consumer_running[progress_id]
            if progress_id in self._update_queue:
                del self._update_queue[progress_id]

    def produce_progress_update(self, progress_id: str, update: ProgressUpdate) -> bool:
        """
        Producer method - add a progress update to the queue.

        Args:
            progress_id: The operation ID
            update: The progress update to enqueue

        Returns:
            True if successful, False if queue is full or not found
        """
        with self._lock:
            q = self._update_queue.get(progress_id)
            if q is None:
                return False
            try:
                q.put_nowait(update)
                return True
            except queue.Full:
                return False

    def cleanup_completed(self, progress_id: str) -> bool:
        """Remove progress entry for a completed operation."""
        with self._lock:
            if progress_id in self._progress:
                info = self._progress[progress_id]
                if info.stage in ['complete', 'error', 'cancelled']:
                    del self._progress[progress_id]
                    return True
            return False

    def cleanup_all_completed(self) -> int:
        """Remove all completed progress entries. Returns count of removed entries."""
        with self._lock:
            completed_ids = [
                pid for pid, info in self._progress.items()
                if info.stage in ['complete', 'error', 'cancelled']
            ]
            for pid in completed_ids:
                del self._progress[pid]
            return len(completed_ids)


# Global progress manager instance
progress_manager = ProgressManager()
