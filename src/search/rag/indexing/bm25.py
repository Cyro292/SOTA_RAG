"""BM25 document indexing."""

import re
from collections.abc import Iterable

from src.db import BaseDatabase

from .base import BaseIndexer, IndexRecord


class BM25Indexer(BaseIndexer):
    """Store tokenized records for BM25 retrieval."""

    def __init__(self, database: BaseDatabase) -> None:
        self.database = database

    def tokenize(self, text: str) -> list[str]:
        """Return lowercase alphanumeric terms."""
        return re.findall(r"\w+", text.lower())

    def index(self, records: Iterable[IndexRecord]) -> int:
        """Store records and their BM25 term lengths."""
        count = 0
        for record in records:
            document_id = record.get("id")
            content = record.get("text")
            if not isinstance(document_id, str) or not document_id:
                raise ValueError("record field 'id' must be a non-empty string")
            if not isinstance(content, str):
                raise TypeError("record field 'text' must be a string")
            tokens = self.tokenize(content)
            metadata = {
                key: value for key, value in record.items() if key not in {"id", "text"}
            }
            metadata["term_count"] = len(tokens)
            self.database.index(document_id, content, (), metadata)
            count += 1
        return count

    def load(self) -> None:
        """Validate that the database's named index exists."""
        if not self.database.is_indexed():
            raise KeyError(f"index does not exist: {self.database.name}")

    def load_or_index(self, records: Iterable[IndexRecord]) -> int:
        """Store records only when the named index does not exist."""
        if self.database.is_indexed():
            return 0
        return self.index(records)
