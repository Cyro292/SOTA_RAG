"""Interface for dense-vector retrieval."""

from abc import ABC, abstractmethod

from src.db import Document


class BaseRetriever(ABC):
    """Abstract interface for retrieving documents."""

    @abstractmethod
    def retrieve(self, query: str, limit: int = 5) -> list[Document]:
        """Retrieve documents relevant to a query."""
        raise NotImplementedError
