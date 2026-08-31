"""Persistent lexical database powered by bm25s."""

import json
from collections.abc import Iterable
from importlib import import_module
from pathlib import Path
from typing import Any, cast

from .base import BaseDatabase, Document


class BM25sDatabase(BaseDatabase):
    """Store documents and rank them with a persisted bm25s index."""

    def __init__(self, path: str | Path, name: str) -> None:
        if not name:
            raise ValueError("database name must not be empty")
        self._path = Path(path)
        self._name = name
        self._bm25s: Any = import_module("bm25s")
        self._documents: dict[str, Document] = {}
        self._retriever: Any | None = None
        self._document_ids: list[str] = []
        self._load()

    @property
    def name(self) -> str:
        """Return the name of this lexical index."""
        return self._name

    def index(
        self,
        document_id: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Create or replace a document and rebuild the BM25 index."""
        self.index_many(((document_id, content, metadata),))

    def index_many(
        self,
        records: Iterable[tuple[str, str, dict[str, Any] | None]],
    ) -> None:
        """Create or replace documents with one BM25 index rebuild."""
        for document_id, content, metadata in records:
            self._documents[document_id] = {
                "id": document_id,
                "content": content,
                "metadata": metadata or {},
            }
        self._rebuild()
        self._save()

    def get(self, document_id: str) -> Document | None:
        """Return one document by primary key."""
        document = self._documents.get(document_id)
        return dict(document) if document is not None else None

    def search(self, query: str, limit: int) -> list[Document]:
        """Return documents ordered by BM25 relevance."""
        if limit < 0:
            raise ValueError("limit must be non-negative")
        if limit == 0 or self._retriever is None:
            return []
        query_tokens = self._bm25s.tokenize([query], show_progress=False)
        identifiers, scores = self._retriever.retrieve(
            query_tokens,
            corpus=self._document_ids,
            k=min(limit, len(self._document_ids)),
            show_progress=False,
        )
        results: list[Document] = []
        for identifier, score in zip(identifiers[0], scores[0], strict=True):
            document = dict(self._documents[str(identifier)])
            document["score"] = float(score)
            results.append(document)
        return results

    def list(self, limit: int | None) -> list[Document]:
        """Return documents in insertion order."""
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        documents = list(self._documents.values())
        selected = documents if limit is None else documents[:limit]
        return [dict(document) for document in selected]

    def delete(self, document_id: str) -> bool:
        """Delete a document and rebuild the BM25 index."""
        if self._documents.pop(document_id, None) is None:
            return False
        self._rebuild()
        self._save()
        return True

    def is_indexed(self) -> bool:
        """Return whether this database contains documents."""
        return bool(self._documents)

    def clear(self) -> bool:
        """Delete all documents from this lexical index."""
        if not self._documents:
            return False
        self._documents.clear()
        self._rebuild()
        self._save()
        return True

    def close(self) -> None:
        """Persist pending index data."""
        self._save()

    def _rebuild(self) -> None:
        self._document_ids = list(self._documents)
        if not self._document_ids:
            self._retriever = None
            return
        corpus = [str(document["content"]) for document in self._documents.values()]
        corpus_tokens = self._bm25s.tokenize(corpus, show_progress=False)
        retriever = self._bm25s.BM25()
        retriever.index(corpus_tokens, show_progress=False)
        self._retriever = retriever

    def _load(self) -> None:
        if not self._path.exists():
            return
        payload = cast(dict[str, Any], json.loads(self._path.read_text(encoding="utf-8")))
        if payload.get("name") != self.name:
            raise ValueError(
                f"BM25 index belongs to {payload.get('name')!r}, not {self.name!r}"
            )
        documents = cast(list[Document], payload.get("documents", []))
        self._documents = {cast(str, document["id"]): document for document in documents}
        self._rebuild()

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"name": self.name, "documents": list(self._documents.values())}
        self._path.write_text(json.dumps(payload), encoding="utf-8")
