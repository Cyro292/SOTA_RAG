"""Factories for supported RAG retrieval setups."""

from src.db import BaseDatabase
from src.search.embeddings import BaseEmbeddingModel

from .indexing import BaseIndexer, BM25Indexer, NaiveIndexer
from .retrieval import BaseRetriever, BM25Retriever, NaiveRetriever

type RagComponents = tuple[BaseIndexer, BaseRetriever]

def get_naive_rag(
    embedder: BaseEmbeddingModel,
    database: BaseDatabase,
) -> RagComponents:
    """Create a naive indexer and retriever sharing the given dependencies."""
    return (
        NaiveIndexer(embedder, database),
        NaiveRetriever(embedder, database),
    )


def get_bm25_naive(database: BaseDatabase) -> RagComponents:
    """Create BM25 indexing and retrieval without an embedding model."""
    return BM25Indexer(database), BM25Retriever(database)
