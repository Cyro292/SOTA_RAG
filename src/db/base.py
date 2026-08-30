"""Shared interface for document databases."""

from abc import ABC, abstractmethod
from typing import Any

type Document = dict[str, Any]
type Vector = tuple[float, ...]


class BaseDatabase(ABC):
    """Abstract interface implemented by document databases."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the name of the index represented by this database."""
        raise NotImplementedError

    @abstractmethod
    def index(
        self,
        document_id: str,
        content: str,
        vector: Vector,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Create or replace a document in the database."""
        raise NotImplementedError

    @abstractmethod
    def get(self, document_id: str) -> Document | None:
        """Return a document by ID, or None when it does not exist."""
        raise NotImplementedError

    @abstractmethod
    def search(self, vector: Vector, limit: int = 5) -> list[Document]:
        """Return the documents nearest to a dense vector."""
        raise NotImplementedError

    @abstractmethod
    def list(self, limit: int | None = None) -> list[Document]:
        """Return indexed documents in insertion order."""
        raise NotImplementedError

    @abstractmethod
    def delete(self, document_id: str) -> bool:
        """Delete a document and report whether it existed."""
        raise NotImplementedError

    @abstractmethod
    def is_indexed(self) -> bool:
        """Return whether this database contains indexed documents."""
        raise NotImplementedError

    @abstractmethod
    def clear(self) -> bool:
        """Delete all documents from this database's index."""
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """Release database resources."""
        raise NotImplementedError
