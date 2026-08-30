"""Shared interface for language-model generation."""

from abc import ABC, abstractmethod
from typing import Any

type StructuredOutput = dict[str, Any]


class BaseLanguageModel(ABC):
    """Generate normal text or JSON-compatible structured output."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate plain text from a prompt."""
        raise NotImplementedError

    @abstractmethod
    def generate_structured(self, prompt: str) -> StructuredOutput:
        """Generate and parse a JSON object from a prompt."""
        raise NotImplementedError
