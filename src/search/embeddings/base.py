"""Shared interface for dense embedding models."""

from abc import ABC, abstractmethod

from src.db import Vector


class BaseEmbeddingModel(ABC):
    """Convert text into dense vectors for indexing and retrieval."""

    @abstractmethod
    def embed(self, text: str) -> Vector:
        """Return a dense vector representation of text."""
        raise NotImplementedError
