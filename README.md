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
    ├── llm/               # Language-model contracts and implementations
    ├── modal/             # Remote encoder, LLM, and benchmark services
    └── rag/
        ├── encoding/      # Query and document encoder contracts
        ├── transforming/  # Query text transformations
        ├── indexing/      # Indexing contracts and implementations
        ├── retrieval/     # Retrieval contracts and implementations
        └── get_rag.py     # RAG component factories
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
        ├── GraphDatabase
        │   └── SQLiteGraphDatabase
        ├── SQLiteDatabase
        ├── FaissDatabase
        └── FaissIVFPQDatabase
```

`EmbeddingDatabase` supports ordinary single-vector search. `MultiVectorDatabase` additionally stores multiple token vectors per document and ranks multi-vector queries with MaxSim, while remaining compatible with the single-vector naive and HyDE pipelines.

`GraphDatabase` adds graph nodes and directed edges while retaining multi-vector indexing and search. `SQLiteGraphDatabase` stores vectors and graph topology in one named SQLite index.

## Retrieval Methods

### Semantic Retrieval

The semantic baseline uses `sentence-transformers/all-MiniLM-L6-v2` to embed documents and queries. Exact flat FAISS search ranks normalized vectors by inner product, which is equivalent to cosine similarity.

```bash
python scripts/naivereg.py "How does retrieval work?"
```

Create the components with a dataset, encoder, database, and explicit text transformations:

```python
from src.db import FaissDatabase
from src.rag import get_naive_rag
from src.rag.encoding import HuggingFaceEncoder

database = FaissDatabase("indices/semantic.faiss", "example-semantic")
encoder = HuggingFaceEncoder("sentence-transformers/all-MiniLM-L6-v2")
indexer, retriever = get_naive_rag(
    records,
    database,
    encoder,
    128,
    64,
)
indexer.index()
```

### HyDE Retrieval

[HyDE: Precise Zero-Shot Dense Retrieval without Relevance Labels](https://arxiv.org/abs/2212.10496) generates hypothetical documents and retrieves real documents from their embedding neighborhood. This implementation follows the reference aggregation: it samples eight hypotheses, encodes the original query and hypotheses with the document encoder, and averages the resulting single-vector representations. The default example uses a smaller local language model and MiniLM instead of the paper's InstructGPT and Contriever models.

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
from src.rag import get_bm25_naive_rag

indexer, retriever = get_bm25_naive_rag(records, "example-bm25")
```

### ColBERTv2 Retrieval

[ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction](https://arxiv.org/abs/2112.01488) represents queries and documents with normalized 128-dimensional token vectors and scores them with summed MaxSim. This implementation follows the checkpoint's query/document markers, query mask augmentation, document punctuation masking, and exact MaxSim reranking. A database without `MultiVectorDatabase` support raises an error when given multi-vector output.

```python
from src.db import FaissDatabase
from src.rag import get_colbertv2_naive_rag

database = FaissDatabase("indices/colbertv2.faiss", "example-colbertv2")
indexer, retriever = get_colbertv2_naive_rag(
    records,
    database,
)
```

On macOS, use `SQLiteDatabase` for ColBERTv2 if the installed PyTorch and FAISS wheels report an OpenMP duplicate-runtime error. The benchmark script defaults to SQLite exact MaxSim for this reason; FAISS flat and IVF-PQ remain available on compatible environments.

`FaissIVFPQDatabase` is a generic approximate candidate index, not the paper's centroid-plus-residual compression implementation. It ranks approximate passage candidates by summed per-query-token maxima and then applies exact MaxSim. Use the [official ColBERT repository](https://github.com/stanford-futuredata/ColBERT) when paper-equivalent residual compression is required.

### LightRAG Retrieval

LightRAG chunks documents, extracts entities and relationships with a language model, merges equivalent entities, and combines vector retrieval with graph-neighborhood evidence. Local mode expands entity neighborhoods, global mode retrieves relationship themes, and hybrid mode combines both.

```python
from src.db import SQLiteGraphDatabase
from src.rag import NormalizedEntityMatcher, get_lite_rag

database = SQLiteGraphDatabase("indices/lite-rag.sqlite3", "example-lite-rag")
indexer, retriever = get_lite_rag(
    records,
    database,
    encoder,
    language_model,
    NormalizedEntityMatcher(),
)
indexer.load_or_index()
results = retriever.retrieve("How are the organizations connected?", limit=5)
```

Use `DBpediaEntityMatcher()` instead of `NormalizedEntityMatcher()` to resolve unmatched names to canonical DBpedia resources. It falls back safely when DBpedia is unavailable.

### Modal Encoding

`ModalEncoder` runs any newly constructed encoder in a warm Modal GPU container. Encoders load lazily, so wrapping one does not download or initialize its model locally. Document batches are sent in one remote invocation to avoid per-document network overhead.

Authenticate and deploy the shared encoder service:

```bash
modal setup
modal deploy -m src.modal.app
```

Wrap a dense encoder:

```python
from src import ModalEncoder
from src.rag.encoding import HuggingFaceEncoder

encoder = ModalEncoder(
    HuggingFaceEncoder("sentence-transformers/all-MiniLM-L6-v2")
)
```

Wrap ColBERTv2 and select CUDA because the deployed service uses an A10G GPU:

```python
from src import ModalEncoder
from src.rag.encoding import ColBERTv2Encoder

encoder = ModalEncoder(
    ColBERTv2Encoder("colbert-ir/colbertv2.0", 32, 180, "cuda", 1)
)
```

The wrapper defaults to the deployed app `sota-rag-encoder` and class `RemoteEncoder`. Modal scales containers to zero when idle and keeps an active encoder warm for five minutes.

## Persistent Named Indexes

Each database instance is bound to an index name. Both examples use `load_or_index`, so documents are indexed only when that name is absent. Later runs load the existing index and proceed directly to retrieval.

```python
indexed_count = indexer.load_or_index()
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
