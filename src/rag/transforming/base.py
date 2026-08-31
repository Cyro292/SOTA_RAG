"""Interface for transformations applied before text encoding."""

from abc import ABC, abstractmethod


class BaseTextTransformer(ABC):
    """Transform text before it is encoded."""

    @abstractmethod
    def transform(self, text: str) -> str:
        """Return transformed text."""
        raise NotImplementedError
