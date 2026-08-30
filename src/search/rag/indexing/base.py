"""Interface for dense-vector indexing."""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from typing import Any

type IndexRecord = Mapping[str, Any]


class BaseIndexer(ABC):
    """Abstract interface for indexing records."""

    @abstractmethod
    def index(self, records: Iterable[IndexRecord]) -> int:
        """Index records and return the number processed."""
        raise NotImplementedError

    @abstractmethod
    def load(self) -> None:
        """Validate that this database already contains an index."""
        raise NotImplementedError

    @abstractmethod
    def load_or_index(
        self, records: Iterable[IndexRecord]
    ) -> int:
        """Load an index, creating it from records only when absent."""
        raise NotImplementedError
