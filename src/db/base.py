"""Database capability interfaces."""

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any

type Document = dict[str, Any]
type Vector = tuple[float, ...]
type MultiVector = tuple[Vector, ...]
type MultiVectorRecord = tuple[str, str, MultiVector, dict[str, Any] | None]
type GraphNode = dict[str, Any]
type GraphEdge = dict[str, Any]


class BaseDatabase(ABC):
    """Common document storage and lifecycle interface."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the name of the index represented by this database."""
        raise NotImplementedError

    @abstractmethod
    def get(self, document_id: str) -> Document | None:
        """Return a document by ID, or None when it does not exist."""
        raise NotImplementedError

    @abstractmethod
    def list(self, limit: int | None) -> list[Document]:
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


class EmbeddingDatabase(BaseDatabase):
    """Database capable of indexing and searching one vector per request."""

    @abstractmethod
    def index(
        self,
        document_id: str,
        content: str,
        vector: Vector,
        metadata: dict[str, Any] | None,
    ) -> None:
        """Create or replace a single-vector document."""
        raise NotImplementedError

    @abstractmethod
    def search(self, vector: Vector, limit: int) -> list[Document]:
        """Return documents nearest to a single vector."""
        raise NotImplementedError


class MultiVectorDatabase(EmbeddingDatabase):
    """Database capable of token-level multi-vector indexing and search."""

    @abstractmethod
    def index_vectors(
        self,
        document_id: str,
        content: str,
        vectors: MultiVector,
        metadata: dict[str, Any] | None,
    ) -> None:
        """Create or replace a document containing multiple vectors."""
        raise NotImplementedError

    @abstractmethod
    def index_vectors_many(self, records: Iterable[MultiVectorRecord]) -> None:
        """Create or replace multiple multi-vector documents efficiently."""
        raise NotImplementedError

    @abstractmethod
    def search_vectors(
        self,
        vectors: MultiVector,
        limit: int,
        token_limit: int,
    ) -> list[Document]:
        """Return documents ranked by token-level MaxSim."""
        raise NotImplementedError


class GraphDatabase(MultiVectorDatabase):
    """Store vector documents together with graph nodes and edges."""

    @abstractmethod
    def upsert_node(
        self,
        node_id: str,
        kind: str,
        name: str,
        description: str,
        metadata: dict[str, Any] | None,
    ) -> None:
        """Create or replace one graph node."""
        raise NotImplementedError

    @abstractmethod
    def upsert_edge(
        self,
        edge_id: str,
        source_id: str,
        target_id: str,
        description: str,
        keywords: tuple[str, ...],
        weight: float,
        metadata: dict[str, Any] | None,
    ) -> None:
        """Create or replace one directed graph edge."""
        raise NotImplementedError

    @abstractmethod
    def get_node(self, node_id: str) -> GraphNode | None:
        """Return one graph node."""
        raise NotImplementedError

    @abstractmethod
    def list_nodes(self, kind: str | None = None) -> list[GraphNode]:
        """Return graph nodes, optionally filtered by kind."""
        raise NotImplementedError

    @abstractmethod
    def list_edges(self, node_id: str | None = None) -> list[GraphEdge]:
        """Return all edges or edges adjacent to one node."""
        raise NotImplementedError
