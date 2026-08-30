"""SQLite storage with exhaustive cosine-similarity search."""

import json
import math
import sqlite3
from pathlib import Path
from typing import Any, cast

from .base import BaseDatabase, Document, Vector


class SQLiteDatabase(BaseDatabase):
    """Store documents and vectors in SQLite for local experiments."""

    def __init__(self, path: str | Path, name: str) -> None:
        if not name:
            raise ValueError("database name must not be empty")
        self._name = name
        self._connection = sqlite3.connect(path)
        self._connection.row_factory = sqlite3.Row
        self._initialize_schema()

    @property
    def name(self) -> str:
        """Return the name of the index represented by this database."""
        return self._name

    def _initialize_schema(self) -> None:
        columns = self._connection.execute("PRAGMA table_info(documents)").fetchall()
        if columns and not any(row["name"] == "index_name" for row in columns):
            self._connection.execute("ALTER TABLE documents RENAME TO legacy_documents")

        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                index_name TEXT NOT NULL,
                id TEXT NOT NULL,
                content TEXT NOT NULL,
                vector TEXT NOT NULL,
                metadata TEXT NOT NULL,
                PRIMARY KEY (index_name, id)
            )
            """
        )
        if columns and not any(row["name"] == "index_name" for row in columns):
            self._connection.execute(
                """
                INSERT INTO documents (index_name, id, content, vector, metadata)
                SELECT 'default', id, content, vector, metadata FROM legacy_documents
                """
            )
            self._connection.execute("DROP TABLE legacy_documents")
        self._connection.commit()

    def index(
        self,
        document_id: str,
        content: str,
        vector: Vector,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Create or replace a document and its vector."""
        self._connection.execute(
            """
            INSERT INTO documents (index_name, id, content, vector, metadata)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(index_name, id) DO UPDATE SET
                content = excluded.content,
                vector = excluded.vector,
                metadata = excluded.metadata
            """,
            (
                self.name,
                document_id,
                content,
                json.dumps(vector),
                json.dumps(metadata or {}),
            ),
        )
        self._connection.commit()

    def get(self, document_id: str) -> Document | None:
        """Return one document by primary key."""
        row = self._connection.execute(
            """
            SELECT id, content, vector, metadata
            FROM documents WHERE index_name = ? AND id = ?
            """,
            (self.name, document_id),
        ).fetchone()
        return self._document(row) if row is not None else None

    def search(self, vector: Vector, limit: int = 5) -> list[Document]:
        """Return documents ordered by cosine similarity."""
        if limit < 0:
            raise ValueError("limit must be non-negative")
        rows = self._connection.execute(
            """
            SELECT id, content, vector, metadata
            FROM documents WHERE index_name = ?
            """,
            (self.name,),
        ).fetchall()
        ranked = sorted(
            ((self._cosine(vector, self._vector(row)), row) for row in rows),
            key=lambda item: item[0],
            reverse=True,
        )
        return [self._document(row, score) for score, row in ranked[:limit]]

    def list(self, limit: int | None = None) -> list[Document]:
        """Return documents in insertion order."""
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        query = """
            SELECT id, content, vector, metadata
            FROM documents WHERE index_name = ? ORDER BY rowid
        """
        rows = self._connection.execute(query, (self.name,)).fetchall()
        selected = rows if limit is None else rows[:limit]
        return [self._document(row) for row in selected]

    def delete(self, document_id: str) -> bool:
        """Delete a document by primary key."""
        cursor = self._connection.execute(
            "DELETE FROM documents WHERE index_name = ? AND id = ?",
            (self.name, document_id),
        )
        self._connection.commit()
        return cursor.rowcount > 0

    def is_indexed(self) -> bool:
        """Return whether this database contains indexed documents."""
        row = self._connection.execute(
            "SELECT 1 FROM documents WHERE index_name = ? LIMIT 1", (self.name,)
        ).fetchone()
        return row is not None

    def clear(self) -> bool:
        """Delete all documents from this database's index."""
        cursor = self._connection.execute(
            "DELETE FROM documents WHERE index_name = ?", (self.name,)
        )
        self._connection.commit()
        return cursor.rowcount > 0

    def close(self) -> None:
        """Close the SQLite connection."""
        self._connection.close()

    @staticmethod
    def _vector(row: sqlite3.Row) -> Vector:
        values = cast(list[float], json.loads(cast(str, row["vector"])))
        return tuple(float(value) for value in values)

    @classmethod
    def _document(cls, row: sqlite3.Row, score: float | None = None) -> Document:
        document: Document = {
            "id": cast(str, row["id"]),
            "content": cast(str, row["content"]),
            "vector": cls._vector(row),
            "metadata": cast(dict[str, Any], json.loads(cast(str, row["metadata"]))),
        }
        if score is not None:
            document["score"] = score
        return document

    @staticmethod
    def _cosine(left: Vector, right: Vector) -> float:
        if len(left) != len(right):
            raise ValueError("stored and query vectors must have equal dimensions")
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return sum(a * b for a, b in zip(left, right, strict=True)) / (
            left_norm * right_norm
        )
