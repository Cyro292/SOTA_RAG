"""Benchmark BM25, dense, HyDE, and ColBERTv2 on CQADupStack Android."""

import argparse
import gc
import logging
import sys
import time
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqdm.auto import tqdm

from datasets import load_dataset
from src.db import SQLiteDatabase
from src.llm import HuggingFaceLanguageModel
from src.search.embeddings import ColBERTv2Embedder, HuggingFaceEmbedder
from src.search.rag import (
    BaseIndexer,
    BaseRetriever,
    IndexRecord,
    get_bm25_naive,
    get_colbertv2_rag,
    get_hyde_rag,
    get_naive_rag,
)

type Query = tuple[str, str]
type Relevance = dict[str, set[str]]

logger = logging.getLogger("retrieval_benchmark")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=int, default=500)
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--token-limit", type=int, default=256)
    parser.add_argument("--indexing-batch-size", type=int, default=64)
    parser.add_argument("--database", type=Path, default=Path("indices/benchmark.sqlite3"))
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("bm25", "dense", "hyde", "colbertv2"),
        default=("bm25", "dense", "hyde", "colbertv2"),
    )
    parser.add_argument("--rebuild", action="store_true")
    return parser.parse_args()


def load_benchmark(
    document_limit: int,
    query_limit: int,
) -> tuple[list[IndexRecord], list[Query], Relevance]:
    """Load a relevance-preserving subset of CQADupStack Android."""
    logger.info("Loading CQADupStack Android corpus")
    corpus = load_dataset("mteb/cqadupstack-android", "corpus", split="corpus")
    logger.info("Loading queries and relevance judgments")
    queries_data = load_dataset(
        "mteb/cqadupstack-android", "queries", split="queries"
    )
    qrels = load_dataset("mteb/cqadupstack-android", split="test")

    relevance: Relevance = {}
    for row in qrels:
        if float(row["score"]) > 0:
            relevance.setdefault(str(row["query-id"]), set()).add(str(row["corpus-id"]))

    eligible_queries = [
        (str(row["_id"]), str(row["text"]))
        for row in queries_data
        if str(row["_id"]) in relevance
    ]
    eligible_queries.sort(key=lambda query: (len(relevance[query[0]]), query[0]))
    queries = eligible_queries[:query_limit]
    selected_relevance = {query_id: relevance[query_id] for query_id, _ in queries}
    required_ids = set().union(*selected_relevance.values())
    if len(required_ids) > document_limit:
        raise ValueError("document limit is smaller than the selected relevant set")

    selected_rows: dict[str, Any] = {}
    for row in corpus:
        document_id = str(row["_id"])
        if document_id in required_ids:
            selected_rows[document_id] = row
    for row in corpus:
        if len(selected_rows) >= document_limit:
            break
        selected_rows.setdefault(str(row["_id"]), row)

    records: list[IndexRecord] = []
    for document_id, row in selected_rows.items():
        title = str(row["title"]).strip()
        text = str(row["text"]).strip()
        records.append({"id": document_id, "text": f"{title}\n{text}".strip()})
    logger.info(
        "Prepared benchmark subset: %d documents, %d queries, %d relevant documents",
        len(records),
        len(queries),
        len(required_ids),
    )
    return records, queries, selected_relevance


def evaluate(
    method: str,
    retriever: BaseRetriever,
    queries: list[Query],
    relevance: Relevance,
    limit: int,
) -> tuple[float, float, float]:
    """Return Recall@k, MRR@k, and mean query latency in milliseconds."""
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    started = time.perf_counter()
    progress = tqdm(queries, desc=f"Retrieving {method}", unit="query")
    for query_id, query in progress:
        logger.debug("Retrieving query %s: %s", query_id, query)
        results = retriever.retrieve(query, limit)
        retrieved = [str(result["id"]) for result in results]
        relevant = relevance[query_id]
        recalls.append(len(set(retrieved) & relevant) / len(relevant))
        rank = next(
            (position for position, document_id in enumerate(retrieved, 1) if document_id in relevant),
            0,
        )
        reciprocal_ranks.append(1 / rank if rank else 0.0)
    latency = (time.perf_counter() - started) * 1000 / len(queries)
    return (
        sum(recalls) / len(recalls),
        sum(reciprocal_ranks) / len(reciprocal_ranks),
        latency,
    )


def run_method(
    name: str,
    components: Callable[[], tuple[BaseIndexer, BaseRetriever]],
    records: list[IndexRecord],
    queries: list[Query],
    relevance: Relevance,
    limit: int,
    rebuild: bool,
    cleared_indexes: set[str],
) -> tuple[str, float, float, float, float]:
    """Index when necessary and evaluate one retrieval method."""
    logger.info("Initializing %s components", name)
    indexer, retriever = components()
    database = indexer.database
    if rebuild and database.name not in cleared_indexes:
        logger.info("Clearing existing %s index %r", name, database.name)
        database.clear()
        cleared_indexes.add(database.name)
    started = time.perf_counter()
    logger.info("Loading or creating %s index %r", name, database.name)
    indexed = indexer.load_or_index(iter(records))
    indexing_seconds = time.perf_counter() - started if indexed else 0.0
    if indexed:
        logger.info(
            "Indexed %d documents for %s in %.2f seconds",
            indexed,
            name,
            indexing_seconds,
        )
    else:
        logger.info("Loaded existing %s index", name)
    logger.info("Evaluating %s on %d queries", name, len(queries))
    recall, mrr, latency = evaluate(name, retriever, queries, relevance, limit)
    database.close()
    logger.info(
        "%s complete: Recall@%d=%.4f MRR@%d=%.4f latency=%.2f ms/query",
        name,
        limit,
        recall,
        limit,
        mrr,
        latency,
    )
    return name, recall, mrr, latency, indexing_seconds


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for dependency in (
        "bm25s",
        "datasets",
        "faiss",
        "httpx",
        "huggingface_hub",
        "sentence_transformers",
        "transformers",
    ):
        dependency_logger = logging.getLogger(dependency)
        dependency_logger.setLevel(logging.ERROR)
        dependency_logger.propagate = False
    transformers = import_module("transformers")
    transformers.logging.set_verbosity_error()
    transformers.logging.disable_progress_bar()
    logger.info("Starting retrieval benchmark with methods: %s", ", ".join(args.methods))
    args.database.parent.mkdir(parents=True, exist_ok=True)
    records, queries, relevance = load_benchmark(args.documents, args.queries)
    suffix = f"{args.documents}-{args.queries}"
    dense_index_name = f"benchmark-dense-{suffix}"
    colbert_index_name = f"benchmark-colbertv2-{suffix}"
    methods: dict[str, Callable[[], tuple[BaseIndexer, BaseRetriever]]] = {}

    if "bm25" in args.methods:
        methods["bm25"] = lambda: get_bm25_naive(f"benchmark-{suffix}")

    if "dense" in args.methods:

        def create_dense() -> tuple[BaseIndexer, BaseRetriever]:
            logger.info("Loading sentence-transformers dense embedding model")
            embedder = HuggingFaceEmbedder(
                "sentence-transformers/all-MiniLM-L6-v2"
            )
            database = SQLiteDatabase(args.database, dense_index_name)
            return get_naive_rag(embedder, database)

        methods["dense"] = create_dense

    if "hyde" in args.methods:

        def create_hyde() -> tuple[BaseIndexer, BaseRetriever]:
            logger.info("Loading dense embedder and HyDE language model")
            embedder = HuggingFaceEmbedder(
                "sentence-transformers/all-MiniLM-L6-v2"
            )
            language_model = HuggingFaceLanguageModel(
                "HuggingFaceTB/SmolLM2-135M-Instruct",
                128,
            )
            database = SQLiteDatabase(args.database, dense_index_name)
            return get_hyde_rag(
                embedder,
                language_model,
                database,
            )

        methods["hyde"] = create_hyde

    if "colbertv2" in args.methods:

        def create_colbertv2() -> tuple[BaseIndexer, BaseRetriever]:
            logger.info("Loading ColBERTv2 model on CPU")
            embedder = ColBERTv2Embedder(
                "colbert-ir/colbertv2.0",
                32,
                180,
                "cpu",
                args.torch_threads,
            )
            logger.info("Using SQLite exact MaxSim for ColBERTv2 token search")
            database = SQLiteDatabase(args.database, colbert_index_name)
            return get_colbertv2_rag(
                embedder,
                database,
                args.token_limit,
                args.indexing_batch_size,
            )

        methods["colbertv2"] = create_colbertv2

    logger.info(
        "Dataset ready: CQADupStack Android with %d documents and %d queries",
        len(records),
        len(queries),
    )
    summary: list[tuple[str, float, float, float, float]] = []
    cleared_indexes: set[str] = set()
    for method in args.methods:
        result = run_method(
            method,
            methods[method],
            records,
            queries,
            relevance,
            args.limit,
            args.rebuild,
            cleared_indexes,
        )
        summary.append(result)
        gc.collect()
        logger.info("Released resources for %s", method)

    logger.info("Benchmark summary")
    logger.info("method       recall@k   mrr@k   latency_ms   index_seconds")
    for result in summary:
        logger.info(
            "%-12s %8.4f %7.4f %12.2f %15.2f",
            result[0],
            result[1],
            result[2],
            result[3],
            result[4],
        )


if __name__ == "__main__":
    main()
