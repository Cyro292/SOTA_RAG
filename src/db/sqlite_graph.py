"""SQLite vector storage with graph topology."""

import json
import sqlite3
from pathlib import Path
from typing import Any, cast

from .base import GraphDatabase, GraphEdge, GraphNode
from .sqlite import SQLiteDatabase


class SQLiteGraphDatabase(SQLiteDatabase, GraphDatabase):
    """Persist vector documents, graph nodes, and graph edges in SQLite."""

    def __init__(self, path: str | Path, name: str) -> None:
        super().__init__(path, name)
        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS graph_nodes (
                index_name TEXT NOT NULL, id TEXT NOT NULL, kind TEXT NOT NULL,
                name TEXT NOT NULL, description TEXT NOT NULL, metadata TEXT NOT NULL,
                PRIMARY KEY (index_name, id)
            );
            CREATE TABLE IF NOT EXISTS graph_edges (
                index_name TEXT NOT NULL, id TEXT NOT NULL,
                source_id TEXT NOT NULL, target_id TEXT NOT NULL,
                description TEXT NOT NULL, keywords TEXT NOT NULL,
                weight REAL NOT NULL, metadata TEXT NOT NULL,
                PRIMARY KEY (index_name, id)
            );
            CREATE INDEX IF NOT EXISTS graph_edges_source
                ON graph_edges (index_name, source_id);
            CREATE INDEX IF NOT EXISTS graph_edges_target
                ON graph_edges (index_name, target_id);
            """
        )
        self._connection.commit()

    def upsert_node(
        self,
        node_id: str,
        kind: str,
        name: str,
        description: str,
        metadata: dict[str, Any] | None,
    ) -> None:
        """Create or replace one graph node."""
        self._connection.execute(
            """INSERT INTO graph_nodes
               (index_name, id, kind, name, description, metadata)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(index_name, id) DO UPDATE SET
                 kind=excluded.kind, name=excluded.name,
                 description=excluded.description, metadata=excluded.metadata""",
            (self.name, node_id, kind, name, description, json.dumps(metadata or {})),
        )
        self._connection.commit()

    def upsert_edge(
        self,
        edge_id: str,
        source_id: str,
        target_id: str,
        description: str,
        keywords: tuple[str, ...],
        weight: float,
        metadata: dict[str, Any] | None,
    ) -> None:
        """Create or replace one directed graph edge."""
        self._connection.execute(
            """INSERT INTO graph_edges
               (index_name, id, source_id, target_id, description,
                keywords, weight, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(index_name, id) DO UPDATE SET
                 source_id=excluded.source_id, target_id=excluded.target_id,
                 description=excluded.description, keywords=excluded.keywords,
                 weight=excluded.weight, metadata=excluded.metadata""",
            (
                self.name,
                edge_id,
                source_id,
                target_id,
                description,
                json.dumps(keywords),
                weight,
                json.dumps(metadata or {}),
            ),
        )
        self._connection.commit()

    def get_node(self, node_id: str) -> GraphNode | None:
        """Return one graph node."""
        row = self._connection.execute(
            """SELECT id, kind, name, description, metadata FROM graph_nodes
               WHERE index_name = ? AND id = ?""",
            (self.name, node_id),
        ).fetchone()
        return self._node(row) if row is not None else None

    def list_nodes(self, kind: str | None = None) -> list[GraphNode]:
        """Return graph nodes, optionally filtered by kind."""
        if kind is None:
            rows = self._connection.execute(
                """SELECT id, kind, name, description, metadata FROM graph_nodes
                   WHERE index_name = ? ORDER BY rowid""",
                (self.name,),
            ).fetchall()
        else:
            rows = self._connection.execute(
                """SELECT id, kind, name, description, metadata FROM graph_nodes
                   WHERE index_name = ? AND kind = ? ORDER BY rowid""",
                (self.name, kind),
            ).fetchall()
        return [self._node(row) for row in rows]

    def list_edges(self, node_id: str | None = None) -> list[GraphEdge]:
        """Return all edges or edges adjacent to one node."""
        columns = "id, source_id, target_id, description, keywords, weight, metadata"
        if node_id is None:
            rows = self._connection.execute(
                f"SELECT {columns} FROM graph_edges WHERE index_name = ? ORDER BY rowid",
                (self.name,),
            ).fetchall()
        else:
            rows = self._connection.execute(
                f"""SELECT {columns} FROM graph_edges
                    WHERE index_name = ? AND (source_id = ? OR target_id = ?)
                    ORDER BY weight DESC, rowid""",
                (self.name, node_id, node_id),
            ).fetchall()
        return [self._edge(row) for row in rows]

    def clear(self) -> bool:
        """Delete vector documents and graph topology for this index."""
        changed = super().clear()
        nodes = self._connection.execute(
            "DELETE FROM graph_nodes WHERE index_name = ?", (self.name,)
        )
        edges = self._connection.execute(
            "DELETE FROM graph_edges WHERE index_name = ?", (self.name,)
        )
        self._connection.commit()
        return changed or nodes.rowcount > 0 or edges.rowcount > 0

    @staticmethod
    def _node(row: sqlite3.Row) -> GraphNode:
        return {
            "id": cast(str, row["id"]),
            "kind": cast(str, row["kind"]),
            "name": cast(str, row["name"]),
            "description": cast(str, row["description"]),
            "metadata": json.loads(cast(str, row["metadata"])),
        }

    @staticmethod
    def _edge(row: sqlite3.Row) -> GraphEdge:
        return {
            "id": cast(str, row["id"]),
            "source_id": cast(str, row["source_id"]),
            "target_id": cast(str, row["target_id"]),
            "description": cast(str, row["description"]),
            "keywords": tuple(json.loads(cast(str, row["keywords"]))),
            "weight": float(row["weight"]),
            "metadata": json.loads(cast(str, row["metadata"])),
        }
