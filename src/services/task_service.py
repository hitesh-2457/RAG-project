"""Service for managing background tasks."""
import threading
import time
import logging
from typing import Dict, Any, Callable, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..logging_config import get_logger
from ..infra.progress_manager import progress_manager

logger = get_logger(__name__)
app_logger = logger

class TaskService:
    """Service for managing background tasks."""

    def __init__(self):
        """Initialize the task service."""
        self._tasks: Dict[str, threading.Thread] = {}
        self._task_progress: Dict[str, str] = {}  # progress_id -> task_type
        self._lock = threading.Lock()

    def start_background_task(self, task_id: str, task_func: Callable,
                             *args, **kwargs) -> bool:
        """
        Start a background task.

        Args:
            task_id: Unique identifier for the task
            task_func: Function to execute
            *args: Positional arguments for the function
            **kwargs: Keyword arguments for the function

        Returns:
            True if task started successfully, False otherwise
        """
        try:
            with self._lock:
                if task_id in self._tasks:
                    app_logger.warning(f"Task {task_id} already exists")
                    return False

                def task_wrapper():
                    try:
                        task_func(*args, **kwargs)
                    except Exception as e:
                        app_logger.error(f"Task {task_id} failed: {e}", exc_info=True)
                    finally:
                        with self._lock:
                            if task_id in self._tasks:
                                del self._tasks[task_id]

                thread = threading.Thread(target=task_wrapper, daemon=True)
                thread.start()
                self._tasks[task_id] = thread
                return True
        except Exception as e:
            app_logger.error(f"Failed to start task {task_id}: {e}", exc_info=True)
            return False

    def stop_task(self, task_id: str) -> bool:
        """
        Stop a running task.

        Args:
            task_id: ID of the task to stop

        Returns:
            True if task was stopped, False if not found
        """
        with self._lock:
            if task_id in self._tasks:
                # Note: We can't forcefully stop a thread in Python
                # The best we can do is mark it for cancellation
                # and let the task check for cancellation periodically
                del self._tasks[task_id]
                return True
            return False

    def is_task_running(self, task_id: str) -> bool:
        """
        Check if a task is running.

        Args:
            task_id: ID of the task to check

        Returns:
            True if task is running, False otherwise
        """
        with self._lock:
            if task_id in self._tasks:
                return self._tasks[task_id].is_alive()
            return False

    def get_active_tasks(self) -> Dict[str, bool]:
        """
        Get all active tasks.

        Returns:
            Dictionary mapping task IDs to their running status
        """
        with self._lock:
            return {task_id: thread.is_alive()
                   for task_id, thread in self._tasks.items()}

    def create_progress_tracker(self, progress_id: str, task_type: str,
                               initial_message: str = "Starting...") -> bool:
        """
        Create a progress tracker for a task.

        Args:
            progress_id: Unique identifier for progress tracking
            task_type: Type of task (e.g., "ingestion", "evaluation")
            initial_message: Initial progress message

        Returns:
            True if progress tracker created successfully
        """
        try:
            progress_manager.create_progress(
                progress_id,
                stage="idle",
                message=initial_message,
                progress=0
            )
            self._task_progress[progress_id] = task_type
            return True
        except Exception as e:
            app_logger.error(f"Failed to create progress tracker {progress_id}: {e}", exc_info=True)
            return False

    def update_progress(self, progress_id: str, stage: str, message: str,
                       progress: int, metadata: Dict[str, Any] = None) -> bool:
        """
        Update progress for a task.

        Args:
            progress_id: Progress identifier
            stage: Current stage
            message: Progress message
            progress: Progress percentage (0-100)
            metadata: Additional metadata

        Returns:
            True if progress updated successfully
        """
        try:
            return progress_manager.update_progress(
                progress_id,
                stage=stage,
                message=message,
                progress=progress,
                metadata=metadata
            )
        except Exception as e:
            app_logger.error(f"Failed to update progress {progress_id}: {e}", exc_info=True)
            return False

    def cancel_task(self, progress_id: str) -> bool:
        """
        Cancel a task.

        Args:
            progress_id: Progress identifier

        Returns:
            True if task was cancelled
        """
        try:
            callback = progress_manager.get_cancelled_callback(progress_id)
            result = progress_manager.set_cancelled(progress_id)

            if result:
                app_logger.info(f"Task {progress_id} cancelled")

                # Update progress to show it was cancelled
                progress_manager.update_progress(
                    progress_id,
                    stage="cancelled",
                    message="Task cancelled by user",
                    progress=0
                )

                # Stop consumer and clean up
                progress_manager.stop_producer_consumer(progress_id)
                progress_manager.cleanup_completed(progress_id)

                # Execute cancellation callback if available
                if callback:
                    try:
                        callback()
                    except Exception as e:
                        app_logger.error(f"Error executing cancellation callback: {e}")

            return result
        except Exception as e:
            app_logger.error(f"Failed to cancel task {progress_id}: {e}", exc_info=True)
            return False

    def is_task_cancelled(self, progress_id: str) -> bool:
        """
        Check if a task has been cancelled.

        Args:
            progress_id: Progress identifier

        Returns:
            True if task is cancelled
        """
        try:
            return progress_manager.is_cancelled(progress_id)
        except Exception as e:
            app_logger.error(f"Failed to check cancellation status for {progress_id}: {e}", exc_info=True)
            return False

    def cleanup_completed_task(self, progress_id: str) -> bool:
        """
        Clean up a completed task.

        Args:
            progress_id: Progress identifier

        Returns:
            True if cleaned up successfully
        """
        try:
            return progress_manager.cleanup_completed(progress_id)
        except Exception as e:
            app_logger.error(f"Failed to cleanup task {progress_id}: {e}", exc_info=True)
            return False

    def start_producer_consumer(self, progress_id: str,
                               update_callback: Callable,
                               socketio_emit: Callable = None) -> None:
        """
        Start producer-consumer pattern for progress updates.

        Args:
            progress_id: Progress identifier
            update_callback: Callback for progress updates
            socketio_emit: Optional SocketIO emit function
        """
        try:
            progress_manager.start_producer_consumer(
                progress_id, update_callback, socketio_emit
            )
        except Exception as e:
            app_logger.error(f"Failed to start producer-consumer for {progress_id}: {e}", exc_info=True)

    def stop_producer_consumer(self, progress_id: str) -> None:
        """
        Stop producer-consumer pattern for progress updates.

        Args:
            progress_id: Progress identifier
        """
        try:
            progress_manager.stop_producer_consumer(progress_id)
        except Exception as e:
            app_logger.error(f"Failed to stop producer-consumer for {progress_id}: {e}", exc_info=True)