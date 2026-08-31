"""Interface for dense-vector indexing."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from src.db import BaseDatabase

type IndexRecord = Mapping[str, Any]


class BaseIndexer(ABC):
    """Abstract interface for indexing records."""

    @property
    @abstractmethod
    def database(self) -> BaseDatabase:
        """Return the database populated by this indexer."""
        raise NotImplementedError

    @abstractmethod
    def index(self) -> int:
        """Index the configured dataset and return the number processed."""
        raise NotImplementedError

    @abstractmethod
    def load(self) -> None:
        """Validate that this database already contains an index."""
        raise NotImplementedError

    @abstractmethod
    def load_or_index(self) -> int:
        """Load an index, creating it from the configured dataset when absent."""
        raise NotImplementedError
