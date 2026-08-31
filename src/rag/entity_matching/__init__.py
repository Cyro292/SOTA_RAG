"""Entity matching strategies."""

from .base import BaseEntityMatcher
from .dbpedia import DBpediaEntityMatcher
from .normalized import NormalizedEntityMatcher

__all__ = ["BaseEntityMatcher", "DBpediaEntityMatcher", "NormalizedEntityMatcher"]
