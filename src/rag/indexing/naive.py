"""Encoder-driven vector indexing."""

from collections.abc import Iterable

from tqdm.auto import tqdm

from src.db import EmbeddingDatabase, MultiVectorDatabase, MultiVectorRecord

from ..encoding import BaseEncoder
from ..transforming import BaseTextTransformer
from .base import BaseIndexer, IndexRecord


class NaiveIndexer(BaseIndexer):
    """Transform and encode a dataset into a vector database."""

    def __init__(
        self,
        records: Iterable[IndexRecord],
        text_transformer: BaseTextTransformer,
        encoder: BaseEncoder,
        database: EmbeddingDatabase,
        batch_size: int,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.records = records
        self.text_transformer = text_transformer
        self.encoder = encoder
        self._database = database
        self.batch_size = batch_size

    @property
    def database(self) -> EmbeddingDatabase:
        """Return the vector database populated by this indexer."""
        return self._database

    def index(self) -> int:
        """Transform, encode, and index the configured dataset."""
        count = 0
        batch: list[tuple[str, str, str, dict[str, object]]] = []
        for record in tqdm(self.records, desc="Encoding documents", unit="doc"):
            document_id = record.get("id")
            content = record.get("text")
            if not isinstance(document_id, str) or not document_id:
                raise ValueError("record field 'id' must be a non-empty string")
            if not isinstance(content, str):
                raise TypeError("record field 'text' must be a string")
            metadata = {
                key: value for key, value in record.items() if key not in {"id", "text"}
            }
            transformed_text = self.text_transformer.transform(content)
            batch.append((document_id, content, transformed_text, metadata))
            if len(batch) == self.batch_size:
                self._index_batch(batch)
                batch.clear()
            count += 1
        if batch:
            self._index_batch(batch)
        return count

    def _index_batch(
        self, batch: list[tuple[str, str, str, dict[str, object]]]
    ) -> None:
        vectors_batch = self.encoder.encode_documents(
            [transformed_text for _, _, transformed_text, _ in batch]
        )
        if len(vectors_batch) != len(batch):
            raise ValueError("encoder returned an unexpected number of documents")
        if isinstance(self.database, MultiVectorDatabase):
            records: list[MultiVectorRecord] = [
                (document_id, content, vectors, metadata)
                for (document_id, content, _, metadata), vectors in zip(
                    batch, vectors_batch, strict=True
                )
            ]
            self.database.index_vectors_many(records)
            return
        for (document_id, content, _, metadata), vectors in zip(
            batch, vectors_batch, strict=True
        ):
            if len(vectors) != 1:
                raise TypeError(
                    f"database {type(self.database).__name__} does not support "
                    "multi-vector indexing"
                )
            self.database.index(document_id, content, vectors[0], metadata)

    def load(self) -> None:
        """Validate that the database's named index exists."""
        if not self.database.is_indexed():
            raise KeyError(f"index does not exist: {self.database.name}")

    def load_or_index(self) -> int:
        """Encode the configured dataset only when the index is absent."""
        if self.database.is_indexed():
            return 0
        return self.index()
