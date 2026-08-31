"""BM25 document retrieval."""

from src.db import BM25sDatabase, Document

from .base import BaseRetriever


class BM25Retriever(BaseRetriever):
    """Retrieve documents from a bm25s lexical database."""

    def __init__(self, database: BM25sDatabase) -> None:
        self.database = database

    def retrieve(self, query: str, limit: int = 5) -> list[Document]:
        """Return documents ordered by BM25 relevance."""
        return self.database.search(query, limit)
