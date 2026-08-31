"""Naive dense-vector retrieval."""

from src.db import Document, EmbeddingDatabase
from src.search.embeddings import BaseEmbeddingModel

from .base import BaseRetriever


class NaiveRetriever(BaseRetriever):
    """Embed a query and return its nearest stored documents."""

    def __init__(
        self,
        embedder: BaseEmbeddingModel,
        database: EmbeddingDatabase,
    ) -> None:
        self.embedder = embedder
        self.database = database

    def retrieve(self, query: str, limit: int = 5) -> list[Document]:
        """Retrieve documents nearest to the query embedding."""
        if limit < 0:
            raise ValueError("limit must be non-negative")
        return self.database.search(self.embedder.embed(query), limit)
