"""Interfaces for role-aware text encoders."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from src.db import MultiVector


class BaseEncoder(ABC):
    """Encode queries and documents into one or more vectors."""

    @abstractmethod
    def encode_query(self, text: str) -> MultiVector:
        """Encode text for retrieval."""
        raise NotImplementedError

    @abstractmethod
    def encode_document(self, text: str) -> MultiVector:
        """Encode text for indexing."""
        raise NotImplementedError

    def encode_queries(self, texts: Sequence[str]) -> tuple[MultiVector, ...]:
        """Encode a batch of queries."""
        return tuple(self.encode_query(text) for text in texts)

    def encode_documents(self, texts: Sequence[str]) -> tuple[MultiVector, ...]:
        """Encode a batch of documents."""
        return tuple(self.encode_document(text) for text in texts)


class TrainableEncoder(BaseEncoder):
    """Encoder that can update its parameters from a text corpus."""

    @abstractmethod
    def train(self, texts: Sequence[str]) -> None:
        """Train or fine-tune the encoder on a batch of text."""
        raise NotImplementedError
