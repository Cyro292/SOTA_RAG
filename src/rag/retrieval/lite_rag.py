"""LightRAG local, global, and hybrid retrieval."""

from typing import Any, Literal, cast

from src.db import Document, GraphDatabase, GraphEdge
from src.llm import BaseLanguageModel

from ..encoding import BaseEncoder
from .base import BaseRetriever

type LiteRAGMode = Literal["local", "global", "hybrid"]


class LiteRAGRetriever(BaseRetriever):
    """Retrieve vector matches and graph-neighborhood evidence."""

    def __init__(
        self,
        database: GraphDatabase,
        encoder: BaseEncoder,
        language_model: BaseLanguageModel,
        mode: LiteRAGMode = "hybrid",
        candidate_limit: int = 64,
        token_limit: int = 128,
    ) -> None:
        if candidate_limit <= 0 or token_limit <= 0:
            raise ValueError("candidate_limit and token_limit must be positive")
        self.database = database
        self.encoder = encoder
        self.language_model = language_model
        self.mode = mode
        self.candidate_limit = candidate_limit
        self.token_limit = token_limit

    def retrieve(self, query: str, limit: int = 5) -> list[Document]:
        """Retrieve evidence using local, global, or hybrid graph context."""
        if limit < 0:
            raise ValueError("limit must be non-negative")
        if limit == 0:
            return []
        low_level, high_level = self._keywords(query)
        search_text = self._search_text(query, low_level, high_level)
        vectors = self.encoder.encode_query(search_text)
        matches = self.database.search_vectors(
            vectors, self.candidate_limit, self.token_limit
        )
        selected: list[Document] = []
        seen: set[str] = set()
        if self.mode in {"local", "hybrid"}:
            self._add_local(matches, selected, seen)
        if self.mode in {"global", "hybrid"}:
            self._add_global(matches, selected, seen)
        for match in matches:
            self._append(match, selected, seen)
        return selected[:limit]

    def _keywords(self, query: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
        try:
            output = self.language_model.generate_structured(
                "Extract query keywords. Return JSON with 'low_level_keywords' for "
                "specific entities and 'high_level_keywords' for concepts.\n\n"
                f"Query: {query}"
            )
        except (TypeError, ValueError, RuntimeError):
            return (), ()
        return (
            self._string_tuple(output.get("low_level_keywords")),
            self._string_tuple(output.get("high_level_keywords")),
        )

    def _search_text(
        self,
        query: str,
        low_level: tuple[str, ...],
        high_level: tuple[str, ...],
    ) -> str:
        if self.mode == "local":
            keywords = low_level
        elif self.mode == "global":
            keywords = high_level
        else:
            keywords = low_level + high_level
        return " ".join((query, *keywords))

    def _add_local(
        self, matches: list[Document], selected: list[Document], seen: set[str]
    ) -> None:
        for match in matches:
            metadata = cast(dict[str, Any], match.get("metadata", {}))
            if metadata.get("kind") != "entity":
                continue
            self._append(match, selected, seen)
            node_id = cast(str, match["id"])
            for edge in self.database.list_edges(node_id):
                self._append_edge(edge, selected, seen)

    def _add_global(
        self, matches: list[Document], selected: list[Document], seen: set[str]
    ) -> None:
        for match in matches:
            metadata = cast(dict[str, Any], match.get("metadata", {}))
            if metadata.get("kind") == "relationship":
                self._append(match, selected, seen)
                self._append_chunks(metadata, selected, seen)

    def _append_edge(
        self, edge: GraphEdge, selected: list[Document], seen: set[str]
    ) -> None:
        edge_id = cast(str, edge["id"])
        document = self.database.get(f"relationship:{edge_id}")
        if document is not None:
            self._append(document, selected, seen)
        metadata = cast(dict[str, Any], edge.get("metadata", {}))
        self._append_chunks(metadata, selected, seen)

    def _append_chunks(
        self, metadata: dict[str, Any], selected: list[Document], seen: set[str]
    ) -> None:
        chunk_ids = metadata.get("chunk_ids", [])
        if not isinstance(chunk_ids, list):
            return
        for chunk_id in cast(list[object], chunk_ids):
            if not isinstance(chunk_id, str):
                continue
            document = self.database.get(chunk_id)
            if document is not None:
                self._append(document, selected, seen)

    @staticmethod
    def _append(document: Document, selected: list[Document], seen: set[str]) -> None:
        document_id = document.get("id")
        if isinstance(document_id, str) and document_id not in seen:
            selected.append(document)
            seen.add(document_id)

    @staticmethod
    def _string_tuple(value: object) -> tuple[str, ...]:
        if not isinstance(value, list):
            return ()
        return tuple(
            item.strip()
            for item in cast(list[object], value)
            if isinstance(item, str) and item.strip()
        )
