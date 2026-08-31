"""BM25 document indexing."""

from collections.abc import Iterable

from tqdm.auto import tqdm

from src.db import BM25sDatabase

from .base import BaseIndexer, IndexRecord


class BM25Indexer(BaseIndexer):
    """Store tokenized records for BM25 retrieval."""

    def __init__(
        self, records: Iterable[IndexRecord], database: BM25sDatabase
    ) -> None:
        self.records = records
        self._database = database

    @property
    def database(self) -> BM25sDatabase:
        """Return the BM25 database populated by this indexer."""
        return self._database

    def index(self) -> int:
        """Store records and their BM25 term lengths."""
        documents: list[tuple[str, str, dict[str, object] | None]] = []
        for record in tqdm(self.records, desc="Indexing BM25", unit="doc"):
            document_id = record.get("id")
            content = record.get("text")
            if not isinstance(document_id, str) or not document_id:
                raise ValueError("record field 'id' must be a non-empty string")
            if not isinstance(content, str):
                raise TypeError("record field 'text' must be a string")
            metadata = {
                key: value for key, value in record.items() if key not in {"id", "text"}
            }
            documents.append((document_id, content, metadata))
        self.database.index_many(documents)
        return len(documents)

    def load(self) -> None:
        """Validate that the database's named index exists."""
        if not self.database.is_indexed():
            raise KeyError(f"index does not exist: {self.database.name}")

    def load_or_index(self) -> int:
        """Store records only when the named index does not exist."""
        if self.database.is_indexed():
            return 0
        return self.index()
