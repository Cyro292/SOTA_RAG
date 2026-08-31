"""Factories for supported RAG retrieval setups."""

import re
from collections.abc import Iterable
from pathlib import Path

from src.db import BM25sDatabase, EmbeddingDatabase, GraphDatabase, MultiVectorDatabase
from src.llm import BaseLanguageModel

from .encoding import BaseEncoder, ColBERTv2Encoder, HyDEEncoder
from .entity_matching import BaseEntityMatcher
from .indexing import (
    BaseIndexer,
    BM25Indexer,
    IndexRecord,
    LiteRAGIndexer,
    NaiveIndexer,
)
from .retrieval import (
    BaseRetriever,
    BM25Retriever,
    LiteRAGMode,
    LiteRAGRetriever,
    NaiveRetriever,
)
from .transforming import (
    BaseTextTransformer,
    HyDETextTransformer,
    IdentityTextTransformer,
    TagsTextTransformer,
)

type RagComponents = tuple[BaseIndexer, BaseRetriever]


def get_rag(
    records: Iterable[IndexRecord],
    database: EmbeddingDatabase,
    encoder: BaseEncoder,
    document_transformer: BaseTextTransformer,
    query_transformer: BaseTextTransformer,
    token_limit: int = 128,
    indexing_batch_size: int = 64,
) -> RagComponents:
    """Create a vector indexer and retriever for the configured pipeline."""
    return (
        NaiveIndexer(
            records,
            document_transformer,
            encoder,
            database,
            indexing_batch_size,
        ),
        NaiveRetriever(query_transformer, encoder, database, token_limit),
    )


def get_naive_rag(
    records: Iterable[IndexRecord],
    database: EmbeddingDatabase,
    encoder: BaseEncoder,
    token_limit: int = 128,
    indexing_batch_size: int = 64,
) -> RagComponents:
    """Create identity-transform indexing and retrieval."""
    return get_rag(
        records,
        database,
        encoder,
        IdentityTextTransformer(),
        IdentityTextTransformer(),
        token_limit,
        indexing_batch_size,
    )


def get_hyde_naive_rag(
    records: Iterable[IndexRecord],
    database: EmbeddingDatabase,
    encoder: BaseEncoder,
    language_model: BaseLanguageModel,
    token_limit: int = 128,
    indexing_batch_size: int = 64,
    hypothesis_count: int = 8,
    include_query: bool = True,
) -> RagComponents:
    """Create paper-faithful HyDE retrieval with averaged document embeddings."""
    hyde_encoder = HyDEEncoder(
        encoder, language_model, hypothesis_count, include_query
    )
    return get_rag(
        records,
        database,
        hyde_encoder,
        IdentityTextTransformer(),
        IdentityTextTransformer(),
        token_limit,
        indexing_batch_size,
    )


def get_tags_naive_rag(
    records: Iterable[IndexRecord],
    database: EmbeddingDatabase,
    encoder: BaseEncoder,
    language_model: BaseLanguageModel,
    tag_count: int = 5,
    token_limit: int = 128,
    indexing_batch_size: int = 64,
) -> RagComponents:
    """Create identity document indexing with tag-augmented queries."""
    return get_rag(
        records,
        database,
        encoder,
        IdentityTextTransformer(),
        TagsTextTransformer(language_model, tag_count),
        token_limit,
        indexing_batch_size,
    )


def get_colbertv2_naive_rag(
    records: Iterable[IndexRecord],
    database: MultiVectorDatabase,
    model_name: str = "colbert-ir/colbertv2.0",
    query_max_length: int = 32,
    document_max_length: int = 180,
    device: str = "cpu",
    torch_threads: int = 1,
    token_limit: int = 128,
    indexing_batch_size: int = 64,
) -> RagComponents:
    """Create multi-vector indexing and retrieval with ColBERTv2."""
    encoder = ColBERTv2Encoder(
        model_name,
        query_max_length,
        document_max_length,
        device,
        torch_threads,
    )
    return get_rag(
        records,
        database,
        encoder,
        IdentityTextTransformer(),
        IdentityTextTransformer(),
        token_limit,
        indexing_batch_size,
    )


def get_hyde_colbertv2_rag(
    records: Iterable[IndexRecord],
    database: MultiVectorDatabase,
    language_model: BaseLanguageModel,
    model_name: str = "colbert-ir/colbertv2.0",
    query_max_length: int = 32,
    document_max_length: int = 180,
    device: str = "cpu",
    torch_threads: int = 1,
    token_limit: int = 128,
    indexing_batch_size: int = 64,
) -> RagComponents:
    """Create experimental HyDE-inspired ColBERTv2 query expansion."""
    encoder = ColBERTv2Encoder(
        model_name,
        query_max_length,
        document_max_length,
        device,
        torch_threads,
    )
    return get_rag(
        records,
        database,
        encoder,
        IdentityTextTransformer(),
        HyDETextTransformer(language_model),
        token_limit,
        indexing_batch_size,
    )


def get_tags_colbertv2_rag(
    records: Iterable[IndexRecord],
    database: MultiVectorDatabase,
    language_model: BaseLanguageModel,
    tag_count: int = 5,
    model_name: str = "colbert-ir/colbertv2.0",
    query_max_length: int = 32,
    document_max_length: int = 180,
    device: str = "cpu",
    torch_threads: int = 1,
    token_limit: int = 128,
    indexing_batch_size: int = 64,
) -> RagComponents:
    """Create ColBERTv2 retrieval with tag-augmented queries."""
    encoder = ColBERTv2Encoder(
        model_name,
        query_max_length,
        document_max_length,
        device,
        torch_threads,
    )
    return get_rag(
        records,
        database,
        encoder,
        IdentityTextTransformer(),
        TagsTextTransformer(language_model, tag_count),
        token_limit,
        indexing_batch_size,
    )


def get_bm25_naive_rag(
    records: Iterable[IndexRecord], name: str
) -> RagComponents:
    """Create a persisted BM25 indexer and retriever."""
    filename = re.sub(r"[^a-zA-Z0-9._-]", "_", name)
    if not filename:
        raise ValueError("index name must contain a valid filename character")
    database = BM25sDatabase(Path("indices") / f"{filename}.bm25.json", name)
    return BM25Indexer(records, database), BM25Retriever(database)


def get_lite_rag(
    records: Iterable[IndexRecord],
    database: GraphDatabase,
    encoder: BaseEncoder,
    language_model: BaseLanguageModel,
    entity_matcher: BaseEntityMatcher,
    mode: LiteRAGMode = "hybrid",
    chunk_size: int = 1200,
    chunk_overlap: int = 100,
    extraction_batch_size: int = 16,
    candidate_limit: int = 64,
    token_limit: int = 128,
) -> RagComponents:
    """Create LightRAG graph indexing and hybrid retrieval components."""
    return (
        LiteRAGIndexer(
            records,
            database,
            encoder,
            language_model,
            entity_matcher,
            chunk_size,
            chunk_overlap,
            extraction_batch_size,
        ),
        LiteRAGRetriever(
            database,
            encoder,
            language_model,
            mode,
            candidate_limit,
            token_limit,
        ),
    )
