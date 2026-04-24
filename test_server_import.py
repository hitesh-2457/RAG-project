#!/usr/bin/env python
"""Test script to verify server imports work correctly."""
import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Test imports
try:
    # Test core imports
    from src.application.rag_pipeline import RAGPipeline
    print("RAGPipeline imported successfully")

    from src.domain.dataset import DatasetLoader, DatasetConfig
    print("DatasetLoader and DatasetConfig imported successfully")

    from src.domain.embedding import EmbeddingService
    print("EmbeddingService imported successfully")

    from src.domain.vector_db import VectorDatabase, VectorDatabaseConfig
    print("VectorDatabase imported successfully")

    # Test Flask imports
    from flask import Flask
    print("Flask imported successfully")

    from flask_cors import CORS
    print("Flask-CORS imported successfully")

    from flask_socketio import SocketIO
    print("Flask-SocketIO imported successfully")

    print("\nAll imports successful! Server is ready to run.")

except ImportError as e:
    print(f"Import error: {e}")
    sys.exit(1)
except Exception as e:
    print(f"Error: {e}")
    sys.exit(1)