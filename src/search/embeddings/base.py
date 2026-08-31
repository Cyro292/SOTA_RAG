"""Shared interface for dense embedding models."""

from abc import ABC, abstractmethod

from src.db import MultiVector, Vector


class BaseEmbeddingModel(ABC):
    """Convert text into dense vectors for indexing and retrieval."""

    @abstractmethod
    def embed(self, text: str) -> Vector:
        """Return a dense vector representation of text."""
        raise NotImplementedError


class BaseMultiVectorEmbeddingModel(ABC):
    """Convert queries and documents into token-level vector matrices."""

    @abstractmethod
    def embed_query(self, text: str) -> MultiVector:
        """Return token vectors for a query."""
        raise NotImplementedError

    @abstractmethod
    def embed_document(self, text: str) -> MultiVector:
        """Return token vectors for a document."""
        raise NotImplementedError
