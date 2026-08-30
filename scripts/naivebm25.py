"""Index the example CSV and run naive BM25 retrieval."""

import argparse
import csv
import sys
from collections.abc import Iterable
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.db import SQLiteDatabase
from src.search.rag import IndexRecord, get_bm25_naive


def read_records(path: Path) -> Iterable[IndexRecord]:
    """Yield CSV rows as records accepted by the indexer."""
    with path.open(encoding="utf-8", newline="") as dataset:
        for row in csv.DictReader(dataset):
            yield {str(key): value for key, value in row.items() if key is not None}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default="SQLite database")
    parser.add_argument("--dataset", type=Path, default=Path("datasets/example.csv"))
    parser.add_argument("--name", default="example-bm25")
    parser.add_argument("--database", type=Path, default=Path("indices/bm25.sqlite3"))
    parser.add_argument("--limit", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.database.parent.mkdir(parents=True, exist_ok=True)
    database = SQLiteDatabase(args.database, args.name)
    try:
        indexer, retriever = get_bm25_naive(database)
        indexed = indexer.load_or_index(read_records(args.dataset))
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
