# SOTA RAG

A research workspace for implementing and comparing retrieval-augmented generation (RAG) techniques.

The current baseline provides two local retrieval methods behind shared indexing, retrieval, and database interfaces:

- Semantic retrieval with Hugging Face sentence embeddings and cosine similarity.
- Lexical retrieval with BM25 scoring and no embedding model.

## Project Structure

```text
.
├── datasets/              # Source datasets
├── indices/               # Generated local indexes (database files are ignored)
├── scripts/
│   ├── naivebm25.py       # BM25 example
│   └── naivereg.py        # Embedding-based example
└── src/
    ├── db/                # Database contracts and SQLite implementation
    └── search/
        ├── embeddings/    # Embedding contracts and Hugging Face implementation
        └── rag/
            ├── indexing/  # Indexing contracts and implementations
            ├── retrieval/ # Retrieval contracts and implementations
            └── get_rag.py # RAG component factories
```

## Setup

Python 3.14 or newer is recommended.

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Retrieval Methods

### Semantic Retrieval

The semantic baseline uses `sentence-transformers/all-MiniLM-L6-v2` to embed documents and queries. SQLite stores the normalized vectors, and retrieval performs exhaustive cosine-similarity ranking.

```bash
python scripts/naivereg.py "How does retrieval work?"
```

Create the components programmatically with a replaceable embedding model and database:

```python
from src.db import SQLiteDatabase
from src.search.embeddings import HuggingFaceEmbedder
from src.search.rag import get_naive_rag

database = SQLiteDatabase("indices/semantic.sqlite3", "example-semantic")
embedder = HuggingFaceEmbedder()
indexer, retriever = get_naive_rag(embedder, database)
```

### BM25 Retrieval

The BM25 baseline ranks documents using lexical term frequency, inverse document frequency, and document-length normalization. It does not require an embedding model.

```bash
python scripts/naivebm25.py "SQLite database"
```

Create the components programmatically with any supported database:

```python
from src.db import SQLiteDatabase
from src.search.rag import get_bm25_naive

database = SQLiteDatabase("indices/bm25.sqlite3", "example-bm25")
indexer, retriever = get_bm25_naive(database)
```

## Persistent Named Indexes

Each database instance is bound to an index name. Both examples use `load_or_index`, so documents are indexed only when that name is absent. Later runs load the existing index and proceed directly to retrieval.

```python
indexed_count = indexer.load_or_index(records)
results = retriever.retrieve("query", limit=5)
```

Use `--name` to select a named index and `--database` to select its SQLite file:

```bash
python scripts/naivebm25.py --name docs-v1 --database indices/search.sqlite3
```

## Verification

```bash
pyright
ruff check src scripts
```

## Status

This is an experimental baseline. SQLite similarity search is exhaustive and intended for local evaluation rather than large-scale production workloads.
