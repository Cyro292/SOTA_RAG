"""Factories for supported RAG retrieval setups."""

import re
from pathlib import Path

from src.db import BM25sDatabase, EmbeddingDatabase, MultiVectorDatabase
from src.llm import BaseLanguageModel
from src.search.embeddings import BaseEmbeddingModel, BaseMultiVectorEmbeddingModel

from .indexing import BaseIndexer, BM25Indexer, ColBERTv2Indexer, NaiveIndexer
from .retrieval import (
    BaseRetriever,
    BM25Retriever,
    ColBERTv2Retriever,
    HyDERetriever,
    NaiveRetriever,
)

type RagComponents = tuple[BaseIndexer, BaseRetriever]


def get_naive_rag(
    embedder: BaseEmbeddingModel,
    database: EmbeddingDatabase,
) -> RagComponents:
    """Create a naive indexer and retriever sharing the given dependencies."""
    return (
        NaiveIndexer(embedder, database),
        NaiveRetriever(embedder, database),
    )


def get_bm25_naive(name: str) -> RagComponents:
    """Create a persisted bm25s indexing and retrieval setup by name."""
    filename = re.sub(r"[^a-zA-Z0-9._-]", "_", name)
    if not filename:
        raise ValueError("index name must contain a valid filename character")
    database = BM25sDatabase(Path("indices") / f"{filename}.bm25.json", name)
    return BM25Indexer(database), BM25Retriever(database)


def get_hyde_rag(
    embedder: BaseEmbeddingModel,
    language_model: BaseLanguageModel,
    database: EmbeddingDatabase,
) -> RagComponents:
    """Create dense indexing with Hypothetical Document Embeddings retrieval."""
    return (
        NaiveIndexer(embedder, database),
        HyDERetriever(embedder, language_model, database),
    )


def get_colbertv2_rag(
    embedder: BaseMultiVectorEmbeddingModel,
    database: MultiVectorDatabase,
    token_limit: int,
    indexing_batch_size: int,
) -> RagComponents:
    """Create paired ColBERTv2 token indexing and MaxSim retrieval."""
    return (
        ColBERTv2Indexer(embedder, database, indexing_batch_size),
        ColBERTv2Retriever(embedder, database, token_limit),
    )
