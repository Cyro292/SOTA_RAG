"""Run ColBERTv2 retrieval with HyDE or tag query augmentation."""

import argparse
import csv
import sys
from collections.abc import Iterable
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.db import SQLiteDatabase
from src.llm import HuggingFaceLanguageModel
from src.rag import (
    IndexRecord,
    get_hyde_colbertv2_rag,
    get_tags_colbertv2_rag,
)


def read_records(path: Path) -> Iterable[IndexRecord]:
    """Yield CSV rows as records accepted by the indexer."""
    with path.open(encoding="utf-8", newline="") as dataset:
        for row in csv.DictReader(dataset):
            yield {str(key): value for key, value in row.items() if key is not None}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default="How does retrieval work?")
    parser.add_argument("--method", choices=("hyde", "tags"), default="hyde")
    parser.add_argument("--dataset", type=Path, default=Path("datasets/example.csv"))
    parser.add_argument("--database", type=Path, default=Path("indices/colbert.sqlite3"))
    parser.add_argument("--name")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--tag-count", type=int, default=5)
    parser.add_argument("--torch-threads", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.database.parent.mkdir(parents=True, exist_ok=True)
    name = args.name or f"example-colbertv2-{args.method}"
    database = SQLiteDatabase(args.database, name)
    try:
        language_model = HuggingFaceLanguageModel(
            "HuggingFaceTB/SmolLM2-135M-Instruct",
            128,
        )
        records = read_records(args.dataset)
        if args.method == "hyde":
            indexer, retriever = get_hyde_colbertv2_rag(
                records,
                database,
                language_model,
                torch_threads=args.torch_threads,
            )
        else:
            indexer, retriever = get_tags_colbertv2_rag(
                records,
                database,
                language_model,
                tag_count=args.tag_count,
                torch_threads=args.torch_threads,
            )

        indexed = indexer.load_or_index()
        results = retriever.retrieve(args.query, args.limit)
        status = f"Indexed {indexed} documents" if indexed else f"Loaded index {name!r}"
        print(status)
        for result in results:
            score = float(result.get("score", 0.0))
            print(f"{score:.4f}  {result['id']}: {result['content']}")
    finally:
        database.close()


if __name__ == "__main__":
    main()
