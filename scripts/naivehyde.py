"""Index the example CSV and run naive HyDE retrieval with exact FAISS search."""

import argparse
import csv
import sys
from collections.abc import Iterable
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.db import FaissDatabase
from src.llm import HuggingFaceLanguageModel
from src.rag import IndexRecord, get_hyde_naive_rag
from src.rag.encoding import HuggingFaceEncoder


def read_records(path: Path) -> Iterable[IndexRecord]:
    """Yield CSV rows as records accepted by the indexer."""
    with path.open(encoding="utf-8", newline="") as dataset:
        for row in csv.DictReader(dataset):
            yield {str(key): value for key, value in row.items() if key is not None}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default="How does retrieval work?")
    parser.add_argument("--dataset", type=Path, default=Path("datasets/example.csv"))
    parser.add_argument("--name", default="example-hyde")
    parser.add_argument("--database", type=Path, default=Path("indices/hyde.faiss"))
    parser.add_argument("--limit", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.database.parent.mkdir(parents=True, exist_ok=True)
    database = FaissDatabase(args.database, args.name)
    try:
        encoder = HuggingFaceEncoder("sentence-transformers/all-MiniLM-L6-v2")
        language_model = HuggingFaceLanguageModel(
            "HuggingFaceTB/SmolLM2-135M-Instruct",
            128,
            True,
            0.7,
        )
        indexer, retriever = get_hyde_naive_rag(
            read_records(args.dataset),
            database,
            encoder,
            language_model,
            args.limit,
            64,
        )
        indexed = indexer.load_or_index()
        results = retriever.retrieve(args.query, args.limit)
        status = f"Indexed {indexed} documents" if indexed else f"Loaded index {args.name!r}"
        print(status)
        for result in results:
            score = float(result.get("score", 0.0))
            print(f"{score:.4f}  {result['id']}: {result['content']}")
    finally:
        database.close()


if __name__ == "__main__":
    main()
