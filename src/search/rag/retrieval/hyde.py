"""Hypothetical Document Embeddings retrieval."""

from src.db import Document, EmbeddingDatabase
from src.llm import BaseLanguageModel
from src.search.embeddings import BaseEmbeddingModel

from .base import BaseRetriever


class HyDERetriever(BaseRetriever):
    """Retrieve using an embedding of a generated hypothetical document."""

    def __init__(
        self,
        embedder: BaseEmbeddingModel,
        language_model: BaseLanguageModel,
        database: EmbeddingDatabase,
    ) -> None:
        self.embedder = embedder
        self.language_model = language_model
        self.database = database

    def retrieve(self, query: str, limit: int = 5) -> list[Document]:
        """Generate a likely answer passage and search with its embedding."""
        if limit < 0:
            raise ValueError("limit must be non-negative")
        hypothetical_document = self.language_model.generate(
            "Write a concise factual passage that would answer the following question. "
            "Do not discuss the task or mention that the passage is hypothetical.\n\n"
            f"Question: {query}\n\nPassage:"
        )
        return self.database.search(
            self.embedder.embed(hypothetical_document),
            limit,
        )
