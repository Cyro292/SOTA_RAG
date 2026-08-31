"""Paper-faithful Hypothetical Document Embeddings encoder."""

from collections.abc import Sequence

from src.db import MultiVector
from src.llm import BaseLanguageModel

from .base import BaseEncoder


class HyDEEncoder(BaseEncoder):
    """Average document-space embeddings of a query and generated hypotheses."""

    def __init__(
        self,
        encoder: BaseEncoder,
        language_model: BaseLanguageModel,
        hypothesis_count: int = 8,
        include_query: bool = True,
    ) -> None:
        if hypothesis_count <= 0:
            raise ValueError("hypothesis_count must be positive")
        self.encoder = encoder
        self.language_model = language_model
        self.hypothesis_count = hypothesis_count
        self.include_query = include_query

    def encode_query(self, text: str) -> MultiVector:
        """Generate hypotheses and average their document-space vectors."""
        prompt = (
            "Write a passage that answers the question.\n\n"
            f"Question: {text}\n\nPassage:"
        )
        hypotheses = self.language_model.generate_many(
            [prompt] * self.hypothesis_count
        )
        passages = ((text,) if self.include_query else ()) + hypotheses
        encoded = self.encoder.encode_documents(passages)
        if any(len(vectors) != 1 for vectors in encoded):
            raise TypeError("HyDE requires a single-vector document encoder")
        dimensions = len(encoded[0][0])
        averaged = tuple(
            sum(vectors[0][dimension] for vectors in encoded) / len(encoded)
            for dimension in range(dimensions)
        )
        return (averaged,)

    def encode_document(self, text: str) -> MultiVector:
        """Delegate corpus document encoding to the wrapped encoder."""
        return self.encoder.encode_document(text)

    def encode_documents(self, texts: Sequence[str]) -> tuple[MultiVector, ...]:
        """Delegate batched corpus encoding to the wrapped encoder."""
        return self.encoder.encode_documents(texts)
