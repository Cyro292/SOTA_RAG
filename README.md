# SOTA RAG

A research workspace for implementing and comparing retrieval-augmented generation (RAG) techniques.

The current baseline provides four local retrieval methods behind shared indexing, retrieval, and database interfaces:

- Semantic retrieval with Hugging Face sentence embeddings and cosine similarity.
- HyDE retrieval with a generated hypothetical document and semantic search.
- ColBERTv2 retrieval with token-level embeddings and late-interaction MaxSim.
- Lexical retrieval with BM25 scoring and no embedding model.

## Project Structure

```text
.
├── datasets/              # Source datasets
├── indices/               # Generated local indexes (database files are ignored)
├── scripts/
│   ├── naivebm25.py       # BM25 example
│   ├── naivehyde.py       # HyDE example
│   └── naivereg.py        # Direct embedding example
└── src/
    ├── db/                # Database contracts, FAISS, and SQLite implementations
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

## Database Capabilities

Database contracts are layered by retrieval capability:

```text
BaseDatabase
├── BM25sDatabase
└── EmbeddingDatabase
    └── MultiVectorDatabase
        ├── SQLiteDatabase
        ├── FaissDatabase
        └── FaissIVFPQDatabase
```

`EmbeddingDatabase` supports ordinary single-vector search. `MultiVectorDatabase` additionally stores multiple token vectors per document and ranks multi-vector queries with MaxSim, while remaining compatible with the single-vector naive and HyDE pipelines.

## Retrieval Methods

### Semantic Retrieval

The semantic baseline uses `sentence-transformers/all-MiniLM-L6-v2` to embed documents and queries. Exact flat FAISS search ranks normalized vectors by inner product, which is equivalent to cosine similarity.

```bash
python scripts/naivereg.py "How does retrieval work?"
```

Create the components programmatically with a replaceable embedding model and database:

```python
from src.db import FaissDatabase
from src.search.embeddings import HuggingFaceEmbedder
from src.search.rag import get_naive_rag

database = FaissDatabase("indices/semantic.faiss", "example-semantic")
embedder = HuggingFaceEmbedder("sentence-transformers/all-MiniLM-L6-v2")
indexer, retriever = get_naive_rag(embedder, database)
```

### HyDE Retrieval

HyDE generates a hypothetical answer passage with `HuggingFaceTB/SmolLM2-135M-Instruct`, embeds that passage, and compares it with the indexed document vectors using exact flat FAISS search.

```bash
python scripts/naivehyde.py "How does retrieval work?"
```

### BM25 Retrieval

The BM25 baseline uses `bm25s` for lexical indexing and ranking. It creates its own persistent database by name and does not require an embedding model.

```bash
python scripts/naivebm25.py "SQLite database"
```

Create the components programmatically with any supported database:

```python
from src.search.rag import get_bm25_naive

indexer, retriever = get_bm25_naive("example-bm25")
```

### ColBERTv2 Retrieval

ColBERTv2 encodes each document and query as multiple 128-dimensional token vectors. The ColBERTv2 indexer stores document token vectors in a `MultiVectorDatabase`; the retriever performs FAISS token candidate discovery followed by exact MaxSim ranking.

```python
from src.db import FaissDatabase
from src.search.embeddings import ColBERTv2Embedder
from src.search.rag import get_colbertv2_rag

database = FaissDatabase("indices/colbertv2.faiss", "example-colbertv2")
embedder = ColBERTv2Embedder("colbert-ir/colbertv2.0", 32, 180, "cpu", 1)
indexer, retriever = get_colbertv2_rag(embedder, database, 128, 64)
```

On macOS, use `SQLiteDatabase` for ColBERTv2 if the installed PyTorch and FAISS wheels report an OpenMP duplicate-runtime error. The benchmark script defaults to SQLite exact MaxSim for this reason; FAISS flat and IVF-PQ remain available on compatible environments.

## Persistent Named Indexes

Each database instance is bound to an index name. Both examples use `load_or_index`, so documents are indexed only when that name is absent. Later runs load the existing index and proceed directly to retrieval.

```python
indexed_count = indexer.load_or_index(records)
results = retriever.retrieve("query", limit=5)
```

Use `--name` to select a persistent BM25 index:

```bash
python scripts/naivebm25.py --name docs-v1
```

## Verification

```bash
pyright
ruff check src scripts
```

## Status

This is an experimental baseline. Exact flat FAISS search is intended for local evaluation and smaller corpora; the IVF-PQ implementation is available for approximate search at larger scale.
