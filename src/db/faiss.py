"""Persistent exact-search multi-vector FAISS database."""

import json
from collections.abc import Iterable
from importlib import import_module
from pathlib import Path
from typing import Any, cast

from .base import (
    Document,
    MultiVector,
    MultiVectorDatabase,
    MultiVectorRecord,
    Vector,
)


class FaissDatabase(MultiVectorDatabase):
    """Store flattened token vectors with exact FAISS candidate search."""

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
        metadata: dict[str, Any] | None,
    ) -> None:
        """Create or replace a single-vector document."""
        self.index_vectors(document_id, content, (vector,), metadata)

    def index_vectors(
        self,
        document_id: str,
        content: str,
        vectors: MultiVector,
        metadata: dict[str, Any] | None,
    ) -> None:
        """Create or replace a multi-vector document."""
        self.index_vectors_many(((document_id, content, vectors, metadata),))

    def index_vectors_many(self, records: Iterable[MultiVectorRecord]) -> None:
        """Create or replace multiple documents with one FAISS rebuild."""
        for document_id, content, vectors, metadata in records:
            self._validate_vectors(vectors)
            self._documents[document_id] = {
                "id": document_id,
                "content": content,
                "vectors": vectors,
                "metadata": metadata or {},
            }
        self._rebuild()
        self._save()

    def get(self, document_id: str) -> Document | None:
        """Return one document by primary key."""
        document = self._documents.get(document_id)
        return dict(document) if document is not None else None

    def search(self, vector: Vector, limit: int) -> list[Document]:
        """Return documents nearest to a single vector."""
        token_limit = max(len(self._vector_ids), 1)
        return self.search_vectors((vector,), limit, token_limit)

    def search_vectors(
        self,
        vectors: MultiVector,
        limit: int,
        token_limit: int,
    ) -> list[Document]:
        """Find token candidates with FAISS and rank documents by exact MaxSim."""
        if limit < 0 or token_limit <= 0:
            raise ValueError("limit must be non-negative and token_limit must be positive")
        if limit == 0 or self._index is None or not self._vector_ids:
            return []
        self._validate_vectors(vectors)
        if len(vectors[0]) != self._index.d:
            raise ValueError("stored and query vectors must have equal dimensions")

        query = self._numpy.asarray(vectors, dtype="float32")
        self._faiss.normalize_L2(query)
        candidate_count = min(token_limit, len(self._vector_ids))
        distances, positions = self._index.search(query, candidate_count)
        approximate_scores: dict[str, list[float]] = {}
        for query_index, (query_distances, query_positions) in enumerate(
            zip(distances, positions, strict=True)
        ):
            for distance, position in zip(
                query_distances, query_positions, strict=True
            ):
                if position < 0:
                    continue
                document_id = self._vector_ids[int(position)]
                token_scores = approximate_scores.setdefault(
                    document_id, [-1.0] * len(vectors)
                )
                token_scores[query_index] = max(
                    token_scores[query_index], float(distance)
                )
        candidate_ids = [
            document_id
            for document_id, _ in sorted(
                approximate_scores.items(),
                key=lambda item: sum(item[1]),
                reverse=True,
            )[:token_limit]
        ]
        ranked = sorted(
            (
                (
                    self._maxsim(vectors, cast(MultiVector, self._documents[id]["vectors"])),
                    id,
                )
                for id in candidate_ids
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        results: list[Document] = []
        for score, document_id in ranked[:limit]:
            document = dict(self._documents[document_id])
            document["score"] = score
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
        self._vector_ids = []
        flattened: list[Vector] = []
        for document_id, document in self._documents.items():
            vectors = cast(MultiVector, document["vectors"])
            flattened.extend(vectors)
            self._vector_ids.extend([document_id] * len(vectors))
        if not flattened:
            self._index = None
            return
        dimensions = {len(vector) for vector in flattened}
        if len(dimensions) != 1:
            raise ValueError("all vectors in a FAISS database must have equal dimensions")
        matrix = self._numpy.asarray(flattened, dtype="float32")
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
        for document in documents:
            raw_vectors = document.get("vectors")
            if raw_vectors is None and "vector" in document:
                raw_vectors = [document["vector"]]
            document["vectors"] = tuple(
                tuple(float(value) for value in cast(list[Any], vector))
                for vector in cast(list[Any], raw_vectors or [])
            )
            document.pop("vector", None)
            self._documents[cast(str, document["id"])] = document
        self._rebuild()

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"name": self.name, "documents": list(self._documents.values())}
        self._metadata_path.write_text(json.dumps(payload), encoding="utf-8")
        if self._index is None:
            self._path.unlink(missing_ok=True)
        else:
            self._faiss.write_index(self._index, str(self._path))

    @staticmethod
    def _validate_vectors(vectors: MultiVector) -> None:
        if not vectors or not vectors[0]:
            raise ValueError("at least one non-empty vector is required")
        if len({len(vector) for vector in vectors}) != 1:
            raise ValueError("all vectors must have equal dimensions")

    def _maxsim(self, query: MultiVector, document: MultiVector) -> float:
        if len(query[0]) != len(document[0]):
            raise ValueError("stored and query vectors must have equal dimensions")
        query_matrix = self._numpy.asarray(query, dtype="float32")
        document_matrix = self._numpy.asarray(document, dtype="float32")
        self._faiss.normalize_L2(query_matrix)
        self._faiss.normalize_L2(document_matrix)
        similarities = query_matrix @ document_matrix.T
        return float(similarities.max(axis=1).sum())
