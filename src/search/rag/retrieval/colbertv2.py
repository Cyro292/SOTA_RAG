"""ColBERTv2 late-interaction retrieval."""

from src.db import Document, MultiVectorDatabase
from src.search.embeddings import BaseMultiVectorEmbeddingModel

from .base import BaseRetriever


class ColBERTv2Retriever(BaseRetriever):
    """Search token vectors and rank candidate documents with MaxSim."""

    def __init__(
        self,
        embedder: BaseMultiVectorEmbeddingModel,
        database: MultiVectorDatabase,
        token_limit: int,
    ) -> None:
        if token_limit <= 0:
            raise ValueError("token_limit must be positive")
        self.embedder = embedder
        self.database = database
        self.token_limit = token_limit

    def retrieve(self, query: str, limit: int = 5) -> list[Document]:
        """Embed query tokens and retrieve documents by late interaction."""
        vectors = self.embedder.embed_query(query)
        return self.database.search_vectors(vectors, limit, self.token_limit)
