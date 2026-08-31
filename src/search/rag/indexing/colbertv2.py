"""ColBERTv2 token-vector document indexing."""

from collections.abc import Iterable

from tqdm.auto import tqdm

from src.db import MultiVectorDatabase, MultiVectorRecord
from src.search.embeddings import BaseMultiVectorEmbeddingModel

from .base import BaseIndexer, IndexRecord


class ColBERTv2Indexer(BaseIndexer):
    """Encode every document as token vectors and persist them together."""

    def __init__(
        self,
        embedder: BaseMultiVectorEmbeddingModel,
        database: MultiVectorDatabase,
        indexing_batch_size: int,
    ) -> None:
        if indexing_batch_size <= 0:
            raise ValueError("indexing_batch_size must be positive")
        self.embedder = embedder
        self.database = database
        self.indexing_batch_size = indexing_batch_size

    def index(self, records: Iterable[IndexRecord]) -> int:
        """Index records containing string `id` and `text` fields."""
        count = 0
        batch: list[MultiVectorRecord] = []
        for record in tqdm(records, desc="Indexing ColBERTv2", unit="doc"):
            document_id = record.get("id")
            content = record.get("text")
            if not isinstance(document_id, str) or not document_id:
                raise ValueError("record field 'id' must be a non-empty string")
            if not isinstance(content, str):
                raise TypeError("record field 'text' must be a string")
            metadata = {
                key: value for key, value in record.items() if key not in {"id", "text"}
            }
            vectors = self.embedder.embed_document(content)
            batch.append((document_id, content, vectors, metadata))
            count += 1
            if len(batch) == self.indexing_batch_size:
                self.database.index_vectors_many(batch)
                batch.clear()
        if batch:
            self.database.index_vectors_many(batch)
        return count

    def load(self) -> None:
        """Validate that the database's named index exists."""
        if not self.database.is_indexed():
            raise KeyError(f"index does not exist: {self.database.name}")

    def load_or_index(self, records: Iterable[IndexRecord]) -> int:
        """Embed documents only when the named index does not exist."""
        if self.database.is_indexed():
            return 0
        return self.index(records)
