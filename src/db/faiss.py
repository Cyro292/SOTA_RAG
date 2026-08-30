"""Persistent exact-search FAISS database."""

import json
from importlib import import_module
from pathlib import Path
from typing import Any, cast

from .base import BaseDatabase, Document, Vector


class FaissDatabase(BaseDatabase):
    """Store documents with exact cosine search using FAISS IndexFlatIP."""

    def __init__(self, path: str | Path, name: str) -> None:
        if not name:
            raise ValueError("database name must not be empty")
        self._path = Path(path)
        self._metadata_path = Path(f"{self._path}.json")
        self._name = name
        self._faiss: Any = import_module("faiss")
        self._numpy: Any = import_module("numpy")
        self._documents: dict[str, Document] = {}
        self._vector_ids: list[str] = []
        self._index: Any | None = None
        self._load()

    @property
    def name(self) -> str:
        """Return the name of the index represented by this database."""
        return self._name

    def index(
        self,
        document_id: str,
        content: str,
        vector: Vector,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Create or replace a document and rebuild the FAISS index."""
        self._documents[document_id] = {
            "id": document_id,
            "content": content,
            "vector": vector,
            "metadata": metadata or {},
        }
        self._rebuild()
        self._save()

    def get(self, document_id: str) -> Document | None:
        """Return one document by primary key."""
        document = self._documents.get(document_id)
        return dict(document) if document is not None else None

    def search(self, vector: Vector, limit: int = 5) -> list[Document]:
        """Return documents ordered by exact cosine similarity."""
        if limit < 0:
            raise ValueError("limit must be non-negative")
        if limit == 0 or self._index is None or not self._vector_ids:
            return []
        if len(vector) != self._index.d:
            raise ValueError("stored and query vectors must have equal dimensions")

        query = self._numpy.asarray([vector], dtype="float32")
        self._faiss.normalize_L2(query)
        scores, positions = self._index.search(query, min(limit, len(self._vector_ids)))
        results: list[Document] = []
        for score, position in zip(scores[0], positions[0], strict=True):
            if position < 0:
                continue
            document = dict(self._documents[self._vector_ids[int(position)]])
            document["score"] = float(score)
            results.append(document)
        return results

    def list(self, limit: int | None = None) -> list[Document]:
        """Return documents in insertion order."""
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        documents = list(self._documents.values())
        selected = documents if limit is None else documents[:limit]
        return [dict(document) for document in selected]

    def delete(self, document_id: str) -> bool:
        """Delete a document and rebuild the FAISS index."""
        if self._documents.pop(document_id, None) is None:
            return False
        self._rebuild()
        self._save()
        return True

    def is_indexed(self) -> bool:
        """Return whether this database contains documents."""
        return bool(self._documents)

    def clear(self) -> bool:
        """Delete all documents and persisted index data."""
        if not self._documents:
            return False
        self._documents.clear()
        self._rebuild()
        self._save()
        return True

    def close(self) -> None:
        """Persist pending data; FAISS holds no external connection."""
        self._save()

    def _build_index(self, matrix: Any) -> Any:
        index = self._faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        return index

    def _rebuild(self) -> None:
        vector_documents = [
            document for document in self._documents.values() if document["vector"]
        ]
        self._vector_ids = [cast(str, document["id"]) for document in vector_documents]
        if not vector_documents:
            self._index = None
            return
        dimensions = {len(cast(Vector, document["vector"])) for document in vector_documents}
        if len(dimensions) != 1:
            raise ValueError("all vectors in a FAISS database must have equal dimensions")
        matrix = self._numpy.asarray(
            [document["vector"] for document in vector_documents], dtype="float32"
        )
        self._faiss.normalize_L2(matrix)
        self._index = self._build_index(matrix)

    def _load(self) -> None:
        if not self._metadata_path.exists():
            return
        payload = cast(
            dict[str, Any], json.loads(self._metadata_path.read_text(encoding="utf-8"))
        )
        if payload.get("name") != self.name:
            raise ValueError(
                f"FAISS index belongs to {payload.get('name')!r}, not {self.name!r}"
            )
        documents = cast(list[dict[str, Any]], payload.get("documents", []))
        self._documents = {
            cast(str, document["id"]): {
                **document,
                "vector": tuple(cast(list[float], document.get("vector", []))),
            }
            for document in documents
        }
        self._rebuild()

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"name": self.name, "documents": list(self._documents.values())}
        self._metadata_path.write_text(json.dumps(payload), encoding="utf-8")
        if self._index is None:
            self._path.unlink(missing_ok=True)
        else:
            self._faiss.write_index(self._index, str(self._path))
