"""Hugging Face single-vector encoder."""

from collections.abc import Iterable
from importlib import import_module
from typing import Protocol, cast

from src.db import MultiVector

from .base import BaseEncoder


class _SentenceTransformer(Protocol):
    def __init__(self, model_name: str) -> None: ...

    def encode(
        self,
        text: str,
        normalize_embeddings: bool,
        show_progress_bar: bool,
    ) -> object: ...


class HuggingFaceEncoder(BaseEncoder):
    """Encode text as one normalized Sentence Transformers vector."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: _SentenceTransformer | None = None

    def _load(self) -> _SentenceTransformer:
        if self._model is not None:
            return self._model
        module = import_module("sentence_transformers")
        model_class = cast(type[_SentenceTransformer], module.SentenceTransformer)
        self._model = model_class(self.model_name)
        return self._model

    def encode_query(self, text: str) -> MultiVector:
        """Encode a query as one vector."""
        return (self._encode(text),)

    def encode_document(self, text: str) -> MultiVector:
        """Encode a document as one vector."""
        return (self._encode(text),)

    def _encode(self, text: str) -> tuple[float, ...]:
        values = cast(
            Iterable[float],
            self._load().encode(
                text,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
        )
        return tuple(float(value) for value in values)
