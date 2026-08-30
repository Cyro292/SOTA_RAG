"""BM25 document retrieval."""

import math
import re
from collections import Counter

from src.db import BaseDatabase, Document

from .base import BaseRetriever


class BM25Retriever(BaseRetriever):
    """Rank all documents with the BM25 scoring function."""

    def __init__(
        self,
        database: BaseDatabase,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.database = database
        self.k1 = k1
        self.b = b

    def tokenize(self, text: str) -> list[str]:
        """Return lowercase alphanumeric terms."""
        return re.findall(r"\w+", text.lower())

    def retrieve(self, query: str, limit: int = 5) -> list[Document]:
        """Return documents ordered by BM25 relevance."""
        if limit < 0:
            raise ValueError("limit must be non-negative")
        documents = self.database.list()
        if not documents:
            return []

        tokenized = [self.tokenize(str(document["content"])) for document in documents]
        average_length = sum(map(len, tokenized)) / len(tokenized)
        query_terms = set(self.tokenize(query))
        document_frequency = {
            term: sum(term in tokens for tokens in tokenized) for term in query_terms
        }

        ranked: list[tuple[float, Document]] = []
        for document, tokens in zip(documents, tokenized, strict=True):
            frequencies = Counter(tokens)
            score = sum(
                self._term_score(
                    frequencies[term],
                    document_frequency[term],
                    len(documents),
                    len(tokens),
                    average_length,
                )
                for term in query_terms
            )
            result = dict(document)
            result["score"] = score
            ranked.append((score, result))

        ranked.sort(key=lambda item: item[0], reverse=True)
        return [document for _, document in ranked[:limit]]

    def _term_score(
        self,
        frequency: int,
        document_frequency: int,
        document_count: int,
        document_length: int,
        average_length: float,
    ) -> float:
        if frequency == 0:
            return 0.0
        inverse_frequency = math.log(
            1 + (document_count - document_frequency + 0.5) / (document_frequency + 0.5)
        )
        normalization = frequency + self.k1 * (
            1 - self.b + self.b * document_length / average_length
        )
        return inverse_frequency * frequency * (self.k1 + 1) / normalization
