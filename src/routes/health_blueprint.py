"""Health check routes blueprint."""
from flask import Blueprint, jsonify

from ..controllers.system_controller import SystemController

# Create blueprint
health_bp = Blueprint('health', __name__)

# Global instance (this will be initialized in the main app)
system_controller = None

def init_health_controller(controller):
    """Initialize health controller."""
    global system_controller
    system_controller = controller

@health_bp.route('/health')
def health_check():
    """Health check endpoint."""
    if system_controller is None:
        return jsonify({"status": "error", "message": "System controller not initialized"}), 500

    return jsonify(system_controller.get_health_status())

@health_bp.route('/ping')
def ping():
    """Simple ping endpoint."""
    return jsonify({"status": "ok", "message": "pong"})