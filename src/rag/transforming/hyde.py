"""Hypothetical Document Embeddings query transformation."""

from src.llm import BaseLanguageModel

from .base import BaseTextTransformer


class HyDETextTransformer(BaseTextTransformer):
    """Generate a hypothetical answer passage from a query."""

    def __init__(self, language_model: BaseLanguageModel) -> None:
        self.language_model = language_model

    def transform(self, text: str) -> str:
        """Generate text likely to occur in a relevant document."""
        return self.language_model.generate(
            "Write a concise factual passage that would answer the following question. "
            "Do not discuss the task or mention that the passage is hypothetical.\n\n"
            f"Question: {text}\n\nPassage:"
        )
