"""Hugging Face sentence-transformer embeddings."""

from collections.abc import Iterable
from importlib import import_module
from typing import Protocol, cast

from src.db import Vector

from .base import BaseEmbeddingModel


class _SentenceTransformer(Protocol):
    def __init__(self, model_name: str) -> None: ...

    def encode(
        self,
        text: str,
        normalize_embeddings: bool,
        show_progress_bar: bool,
    ) -> object: ...


class HuggingFaceEmbedder(BaseEmbeddingModel):
    """Create normalized embeddings with a Sentence Transformers model."""

    def __init__(
        self,
        model_name: str,
    ) -> None:
        module = import_module("sentence_transformers")
        model_class = cast(type[_SentenceTransformer], module.SentenceTransformer)
        self._model = model_class(model_name)

    def embed(self, text: str) -> Vector:
        """Return a normalized dense vector for text."""
        values = cast(
            Iterable[float],
            self._model.encode(
                text,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
        )
        return tuple(float(value) for value in values)
