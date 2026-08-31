"""Deterministic normalized-name entity matching."""

import re
import unicodedata
from collections.abc import Sequence

from src.db import GraphNode

from .base import BaseEntityMatcher


class NormalizedEntityMatcher(BaseEntityMatcher):
    """Match entities after Unicode, case, and whitespace normalization."""

    def match(self, name: str, candidates: Sequence[GraphNode]) -> GraphNode | None:
        """Return the first candidate with the same normalized name."""
        normalized = self.normalize(name)
        for candidate in candidates:
            candidate_name = candidate.get("name")
            if isinstance(candidate_name, str) and self.normalize(candidate_name) == normalized:
                return candidate
        return None

    @staticmethod
    def normalize(name: str) -> str:
        """Return a stable comparison key for an entity name."""
        value = unicodedata.normalize("NFKC", name).casefold().strip()
        return re.sub(r"\s+", " ", value)
