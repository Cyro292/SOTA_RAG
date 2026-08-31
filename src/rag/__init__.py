"""Retrieval-augmented generation components and factories."""

from .encoding import (
    BaseEncoder,
    ColBERTv2Encoder,
    HuggingFaceEncoder,
    TrainableEncoder,
)
from .entity_matching import (
    BaseEntityMatcher,
    DBpediaEntityMatcher,
    NormalizedEntityMatcher,
)
from .get_rag import (
    RagComponents,
    get_bm25_naive_rag,
    get_colbertv2_naive_rag,
    get_hyde_colbertv2_rag,
    get_hyde_naive_rag,
    get_lite_rag,
    get_naive_rag,
    get_rag,
    get_tags_colbertv2_rag,
    get_tags_naive_rag,
)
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

__all__ = [
    "BM25Indexer",
    "BM25Retriever",
    "BaseEncoder",
    "BaseEntityMatcher",
    "BaseIndexer",
    "BaseRetriever",
    "BaseTextTransformer",
    "ColBERTv2Encoder",
    "DBpediaEntityMatcher",
    "HuggingFaceEncoder",
    "HyDETextTransformer",
    "IdentityTextTransformer",
    "IndexRecord",
    "LiteRAGIndexer",
    "LiteRAGMode",
    "LiteRAGRetriever",
    "NaiveIndexer",
    "NaiveRetriever",
    "NormalizedEntityMatcher",
    "RagComponents",
    "TagsTextTransformer",
    "TrainableEncoder",
    "get_bm25_naive_rag",
    "get_colbertv2_naive_rag",
    "get_hyde_colbertv2_rag",
    "get_hyde_naive_rag",
    "get_lite_rag",
    "get_naive_rag",
    "get_rag",
    "get_tags_colbertv2_rag",
    "get_tags_naive_rag",
]
