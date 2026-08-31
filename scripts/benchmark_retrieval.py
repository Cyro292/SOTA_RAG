"""Benchmark BM25, dense, HyDE, and ColBERTv2 on CQADupStack Android."""

import argparse
import gc
import logging
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from importlib import import_module
from pathlib import Path
from typing import Any, cast

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqdm.auto import tqdm

from src.db import (
    FaissIVFPQDatabase,
    FaissIVFPQGraphDatabase,
    GraphDatabase,
    MultiVectorDatabase,
    SQLiteDatabase,
    SQLiteGraphDatabase,
)
from src.llm import HuggingFaceLanguageModel
from src.rag import (
    BaseIndexer,
    BaseRetriever,
    IndexRecord,
    LiteRAGMode,
    get_bm25_naive_rag,
    get_colbertv2_naive_rag,
    get_hyde_colbertv2_rag,
    get_hyde_naive_rag,
    get_lite_rag,
    get_naive_rag,
    get_tags_colbertv2_rag,
    get_tags_naive_rag,
)
from src.rag.encoding import HuggingFaceEncoder
from src.rag.entity_matching import NormalizedEntityMatcher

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
    parser.add_argument("--backend", choices=("sqlite", "ivfpq"), default="sqlite")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--colbert-document-length", type=int, default=180)
    parser.add_argument("--ivf-clusters", type=int, default=256)
    parser.add_argument("--pq-subquantizers", type=int, default=32)
    parser.add_argument("--pq-bits", type=int, default=8)
    parser.add_argument("--ivf-probes", type=int, default=16)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument(
        "--language-model", default="HuggingFaceTB/SmolLM2-135M-Instruct"
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=(
            "bm25",
            "dense",
            "hyde",
            "tags",
            "colbertv2",
            "colbertv2-hyde",
            "colbertv2-tags",
            "literag-local",
            "literag-global",
            "literag-hybrid",
        ),
        default=("bm25", "dense", "hyde", "colbertv2", "literag-hybrid"),
    )
    parser.add_argument("--rebuild", action="store_true")
    return parser.parse_args()


def create_vector_database(
    args: argparse.Namespace, index_name: str
) -> MultiVectorDatabase:
    """Create the selected vector backend for one named index."""
    if args.backend == "sqlite":
        return SQLiteDatabase(args.database, index_name)
    path = args.database.parent / f"{index_name}.faiss"
    return FaissIVFPQDatabase(
        str(path),
        index_name,
        args.ivf_clusters,
        args.pq_subquantizers,
        args.pq_bits,
        args.ivf_probes,
    )


def create_graph_database(
    args: argparse.Namespace, index_name: str
) -> GraphDatabase:
    """Create a graph database using the selected vector backend."""
    if args.backend == "sqlite":
        return SQLiteGraphDatabase(args.database, index_name)
    path = args.database.parent / f"{index_name}.faiss"
    return FaissIVFPQGraphDatabase(
        str(path),
        index_name,
        args.ivf_clusters,
        args.pq_subquantizers,
        args.pq_bits,
        args.ivf_probes,
    )


def load_benchmark(
    document_limit: int,
    query_limit: int,
) -> tuple[list[IndexRecord], list[Query], Relevance]:
    """Load a relevance-preserving subset of CQADupStack Android."""
    datasets: Any = import_module("datasets")
    logger.info("Loading CQADupStack Android corpus")
    corpus = cast(
        Iterable[Mapping[str, Any]],
        datasets.load_dataset("mteb/cqadupstack-android", "corpus", split="corpus"),
    )
    logger.info("Loading queries and relevance judgments")
    queries_data = cast(
        Iterable[Mapping[str, Any]],
        datasets.load_dataset("mteb/cqadupstack-android", "queries", split="queries"),
    )
    qrels = cast(
        Iterable[Mapping[str, Any]],
        datasets.load_dataset("mteb/cqadupstack-android", split="test"),
    )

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
    required_ids: set[str] = {
        document_id
        for relevant_ids in selected_relevance.values()
        for document_id in relevant_ids
    }
    if len(required_ids) > document_limit:
        raise ValueError("document limit is smaller than the selected relevant set")

    selected_rows: dict[str, Mapping[str, Any]] = {}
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
    indexed = indexer.load_or_index()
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
        methods["bm25"] = lambda: get_bm25_naive_rag(
            records, f"benchmark-{suffix}"
        )

    if "dense" in args.methods:

        def create_dense() -> tuple[BaseIndexer, BaseRetriever]:
            logger.info("Loading sentence-transformers dense embedding model")
            encoder = HuggingFaceEncoder(
                "sentence-transformers/all-MiniLM-L6-v2"
            )
            database = create_vector_database(args, dense_index_name)
            return get_naive_rag(
                records,
                database,
                encoder,
                args.token_limit,
                args.indexing_batch_size,
            )

        methods["dense"] = create_dense

    if "hyde" in args.methods:

        def create_hyde() -> tuple[BaseIndexer, BaseRetriever]:
            logger.info("Loading dense embedder and HyDE language model")
            encoder = HuggingFaceEncoder(
                "sentence-transformers/all-MiniLM-L6-v2"
            )
            language_model = HuggingFaceLanguageModel(
                args.language_model,
                128,
                True,
                0.7,
            )
            database = create_vector_database(args, dense_index_name)
            return get_hyde_naive_rag(
                records,
                database,
                encoder,
                language_model,
                args.token_limit,
                args.indexing_batch_size,
            )

        methods["hyde"] = create_hyde

    if "tags" in args.methods:

        def create_tags() -> tuple[BaseIndexer, BaseRetriever]:
            encoder = HuggingFaceEncoder(
                "sentence-transformers/all-MiniLM-L6-v2"
            )
            language_model = HuggingFaceLanguageModel(
                args.language_model, 128
            )
            database = create_vector_database(args, dense_index_name)
            return get_tags_naive_rag(
                records,
                database,
                encoder,
                language_model,
                5,
                args.token_limit,
                args.indexing_batch_size,
            )

        methods["tags"] = create_tags

    if "colbertv2" in args.methods:

        def create_colbertv2() -> tuple[BaseIndexer, BaseRetriever]:
            database = create_vector_database(args, colbert_index_name)
            return get_colbertv2_naive_rag(
                records,
                database,
                "colbert-ir/colbertv2.0",
                32,
                args.colbert_document_length,
                args.device,
                args.torch_threads,
                args.token_limit,
                args.indexing_batch_size,
            )

        methods["colbertv2"] = create_colbertv2

    if "colbertv2-hyde" in args.methods:

        def create_colbertv2_hyde() -> tuple[BaseIndexer, BaseRetriever]:
            language_model = HuggingFaceLanguageModel(
                args.language_model, 128, True, 0.7
            )
            database = create_vector_database(args, colbert_index_name)
            return get_hyde_colbertv2_rag(
                records,
                database,
                language_model,
                "colbert-ir/colbertv2.0",
                32,
                args.colbert_document_length,
                args.device,
                args.torch_threads,
                args.token_limit,
                args.indexing_batch_size,
            )

        methods["colbertv2-hyde"] = create_colbertv2_hyde

    if "colbertv2-tags" in args.methods:

        def create_colbertv2_tags() -> tuple[BaseIndexer, BaseRetriever]:
            language_model = HuggingFaceLanguageModel(
                args.language_model, 128
            )
            database = create_vector_database(args, colbert_index_name)
            return get_tags_colbertv2_rag(
                records,
                database,
                language_model,
                5,
                "colbert-ir/colbertv2.0",
                32,
                args.colbert_document_length,
                args.device,
                args.torch_threads,
                args.token_limit,
                args.indexing_batch_size,
            )

        methods["colbertv2-tags"] = create_colbertv2_tags

    def create_literag(mode: LiteRAGMode) -> tuple[BaseIndexer, BaseRetriever]:
        encoder = HuggingFaceEncoder("sentence-transformers/all-MiniLM-L6-v2")
        language_model = HuggingFaceLanguageModel(
            args.language_model, 128
        )
        database = create_graph_database(args, f"benchmark-literag-{suffix}")
        return get_lite_rag(
            records,
            database,
            encoder,
            language_model,
            NormalizedEntityMatcher(),
            mode,
            1200,
            100,
            16,
            64,
            args.token_limit,
        )

    if "literag-local" in args.methods:
        methods["literag-local"] = lambda: create_literag("local")
    if "literag-global" in args.methods:
        methods["literag-global"] = lambda: create_literag("global")
    if "literag-hybrid" in args.methods:
        methods["literag-hybrid"] = lambda: create_literag("hybrid")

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

    print("method       recall@k   mrr@k   latency_ms   index_seconds")
    for result in summary:
        print(
            f"{result[0]:<12} {result[1]:8.4f} {result[2]:7.4f} "
            f"{result[3]:12.2f} {result[4]:15.2f}"
        )


if __name__ == "__main__":
    main()
