"""Persistent FAISS IVF-PQ vectors with graph topology."""

import json
from pathlib import Path
from typing import Any, cast

from .base import GraphDatabase, GraphEdge, GraphNode
from .faiss_ivfpq import FaissIVFPQDatabase


class FaissIVFPQGraphDatabase(FaissIVFPQDatabase, GraphDatabase):
    """Store graph topology beside an IVF-PQ multi-vector index."""

    def __init__(
        self,
        path: str,
        name: str,
        nlist: int,
        m: int,
        nbits: int,
        nprobe: int,
    ) -> None:
        self._graph_path = Path(f"{path}.graph.json")
        self._nodes: dict[str, GraphNode] = {}
        self._edges: dict[str, GraphEdge] = {}
        super().__init__(path, name, nlist, m, nbits, nprobe)
        self._load_graph()

    def upsert_node(
        self,
        node_id: str,
        kind: str,
        name: str,
        description: str,
        metadata: dict[str, Any] | None,
    ) -> None:
        """Create or replace one graph node."""
        self._nodes[node_id] = {
            "id": node_id,
            "kind": kind,
            "name": name,
            "description": description,
            "metadata": metadata or {},
        }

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
        self._edges[edge_id] = {
            "id": edge_id,
            "source_id": source_id,
            "target_id": target_id,
            "description": description,
            "keywords": keywords,
            "weight": weight,
            "metadata": metadata or {},
        }

    def get_node(self, node_id: str) -> GraphNode | None:
        """Return one graph node."""
        node = self._nodes.get(node_id)
        return dict(node) if node is not None else None

    def list_nodes(self, kind: str | None = None) -> list[GraphNode]:
        """Return graph nodes, optionally filtered by kind."""
        return [
            dict(node)
            for node in self._nodes.values()
            if kind is None or node.get("kind") == kind
        ]

    def list_edges(self, node_id: str | None = None) -> list[GraphEdge]:
        """Return all edges or edges adjacent to one node."""
        edges = [
            edge
            for edge in self._edges.values()
            if node_id is None
            or edge.get("source_id") == node_id
            or edge.get("target_id") == node_id
        ]
        edges.sort(key=lambda edge: float(edge.get("weight", 0.0)), reverse=True)
        return [dict(edge) for edge in edges]

    def clear(self) -> bool:
        """Delete vector documents and graph topology."""
        changed = super().clear()
        graph_changed = bool(self._nodes or self._edges)
        self._nodes.clear()
        self._edges.clear()
        self._save_graph()
        return changed or graph_changed

    def close(self) -> None:
        """Persist vectors and graph topology."""
        super().close()
        self._save_graph()

    def _load_graph(self) -> None:
        if not self._graph_path.exists():
            return
        payload = cast(
            dict[str, Any], json.loads(self._graph_path.read_text(encoding="utf-8"))
        )
        if payload.get("name") != self.name:
            raise ValueError("graph topology belongs to a different named index")
        nodes = cast(list[GraphNode], payload.get("nodes", []))
        edges = cast(list[GraphEdge], payload.get("edges", []))
        self._nodes = {cast(str, node["id"]): node for node in nodes}
        self._edges = {cast(str, edge["id"]): edge for edge in edges}

    def _save_graph(self) -> None:
        self._graph_path.parent.mkdir(parents=True, exist_ok=True)
        self._graph_path.write_text(
            json.dumps(
                {
                    "name": self.name,
                    "nodes": list(self._nodes.values()),
                    "edges": list(self._edges.values()),
                }
            ),
            encoding="utf-8",
        )
