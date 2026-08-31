"""Encoder-driven vector retrieval."""

from src.db import Document, EmbeddingDatabase, MultiVectorDatabase

from ..encoding import BaseEncoder
from ..transforming import BaseTextTransformer
from .base import BaseRetriever


class NaiveRetriever(BaseRetriever):
    """Transform and encode queries before vector retrieval."""

    def __init__(
        self,
        text_transformer: BaseTextTransformer,
        encoder: BaseEncoder,
        database: EmbeddingDatabase,
        token_limit: int,
    ) -> None:
        if token_limit <= 0:
            raise ValueError("token_limit must be positive")
        self.text_transformer = text_transformer
        self.encoder = encoder
        self.database = database
        self.token_limit = token_limit

    def retrieve(self, query: str, limit: int = 5) -> list[Document]:
        """Transform and encode a query, then retrieve matching documents."""
        if limit < 0:
            raise ValueError("limit must be non-negative")
        transformed_query = self.text_transformer.transform(query)
        vectors = self.encoder.encode_query(transformed_query)
        if len(vectors) == 1:
            return self.database.search(vectors[0], limit)
        if not isinstance(self.database, MultiVectorDatabase):
            raise TypeError(
                f"database {type(self.database).__name__} does not support "
                "multi-vector search"
            )
        return self.database.search_vectors(vectors, limit, self.token_limit)
