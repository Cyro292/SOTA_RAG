"""Naive dense-vector record indexing."""

from collections.abc import Iterable

from src.db import BaseDatabase
from src.search.embeddings import BaseEmbeddingModel

from .base import BaseIndexer, IndexRecord


class NaiveIndexer(BaseIndexer):
    """Embed text records and store them without preprocessing."""

    def __init__(
        self,
        embedder: BaseEmbeddingModel,
        database: BaseDatabase,
    ) -> None:
        self.embedder = embedder
        self.database = database

    def index(self, records: Iterable[IndexRecord]) -> int:
        """Index records containing string `id` and `text` fields."""
        count = 0
        for record in records:
            document_id = record.get("id")
            content = record.get("text")
            if not isinstance(document_id, str) or not document_id:
                raise ValueError("record field 'id' must be a non-empty string")
            if not isinstance(content, str):
                raise TypeError("record field 'text' must be a string")

            metadata = {
                key: value for key, value in record.items() if key not in {"id", "text"}
            }
            vector = self.embedder.embed(content)
            self.database.index(document_id, content, vector, metadata)
            count += 1
        return count

    def load(self) -> None:
        """Validate that the database's named index exists."""
        if not self.database.is_indexed():
            raise KeyError(f"index does not exist: {self.database.name}")

    def load_or_index(self, records: Iterable[IndexRecord]) -> int:
        """Select an index, embedding records only when it does not exist."""
        if self.database.is_indexed():
            return 0
        return self.index(records)
