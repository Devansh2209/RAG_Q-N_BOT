"""
Document Q&A Bot Core Application
"""

__version__ = "1.0.0"

# Import main components to make them easily accessible
from .main import app
from .models import DocumentUpload, QueryRequest, QueryResponse, HealthResponse
from .rag import RAGSystem
from .database import VectorDatabase

__all__ = [
    "app",
    "DocumentUpload", 
    "QueryRequest",
    "QueryResponse", 
    "HealthResponse",
    "RAGSystem",
    "VectorDatabase",
]