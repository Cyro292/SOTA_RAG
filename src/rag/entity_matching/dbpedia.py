"""DBpedia-backed entity matching."""

import json
import re
from collections.abc import Sequence
from typing import Any, cast
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from src.db import GraphNode

from .base import BaseEntityMatcher
from .normalized import NormalizedEntityMatcher


class DBpediaEntityMatcher(BaseEntityMatcher):
    """Resolve unmatched entity names with the DBpedia Lookup API."""

    def __init__(
        self,
        endpoint: str = "https://lookup.dbpedia.org/api/search",
        max_results: int = 1,
        timeout_seconds: float = 5.0,
    ) -> None:
        if max_results <= 0 or timeout_seconds <= 0:
            raise ValueError("max_results and timeout_seconds must be positive")
        self.endpoint = endpoint
        self.max_results = max_results
        self.timeout_seconds = timeout_seconds
        self.local_matcher = NormalizedEntityMatcher()

    def match(self, name: str, candidates: Sequence[GraphNode]) -> GraphNode | None:
        """Match locally first, then return the best DBpedia entity."""
        local = self.local_matcher.match(name, candidates)
        if local is not None:
            return local
        query = urlencode(
            {"query": name, "maxResults": self.max_results, "format": "JSON"}
        )
        request = Request(
            f"{self.endpoint}?{query}",
            headers={"Accept": "application/json", "User-Agent": "SOTA-RAG/1.0"},
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                payload = cast(dict[str, Any], json.load(response))
        except (TimeoutError, URLError, json.JSONDecodeError):
            return None
        documents = payload.get("docs", [])
        if not isinstance(documents, list) or not documents:
            return None
        document = cast(object, documents[0])
        if not isinstance(document, dict):
            return None
        typed_document = cast(dict[str, object], document)
        resource = self._first(typed_document.get("resource"))
        label = self._clean(self._first(typed_document.get("label"))) or name.strip()
        if resource is None:
            return None
        description = self._clean(self._first(typed_document.get("comment"))) or ""
        return {
            "id": f"entity:{resource}",
            "kind": "entity",
            "name": label,
            "description": description,
            "metadata": {"dbpedia_uri": resource, "chunk_ids": []},
        }

    @staticmethod
    def _first(value: object) -> str | None:
        if isinstance(value, list) and value and isinstance(value[0], str):
            return value[0]
        if isinstance(value, str):
            return value
        return None

    @staticmethod
    def _clean(value: str | None) -> str | None:
        if value is None:
            return None
        return re.sub(r"</?B>", "", value, flags=re.IGNORECASE)
