"""Embedding interfaces and implementations."""

from .base import BaseEmbeddingModel
from .huggingface import HuggingFaceEmbedder

__all__ = ["BaseEmbeddingModel", "HuggingFaceEmbedder"]
