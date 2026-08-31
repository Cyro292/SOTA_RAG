"""Shared interface for language-model generation."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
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

    def generate_many(self, prompts: Sequence[str]) -> tuple[str, ...]:
        """Generate text for a batch of prompts."""
        return tuple(self.generate(prompt) for prompt in prompts)

    def generate_structured_many(
        self, prompts: Sequence[str]
    ) -> tuple[StructuredOutput, ...]:
        """Generate structured outputs for a batch of prompts."""
        return tuple(self.generate_structured(prompt) for prompt in prompts)
