"""Entity matching strategy interface."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from src.db import GraphNode


class BaseEntityMatcher(ABC):
    """Match an extracted entity name to an existing graph node."""

    @abstractmethod
    def match(self, name: str, candidates: Sequence[GraphNode]) -> GraphNode | None:
        """Return the matching entity node, if one exists."""
        raise NotImplementedError
