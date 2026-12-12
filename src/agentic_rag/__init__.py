"""Agentic RAG: a multi-agent Retrieval-Augmented Generation research assistant."""

from agentic_rag.config import Settings
from agentic_rag.pipeline import AgenticRAG

__all__ = ["AgenticRAG", "Settings"]
__version__ = "1.0.0"
