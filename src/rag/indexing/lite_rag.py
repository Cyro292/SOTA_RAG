"""LightRAG graph and vector indexing."""

import hashlib
from collections.abc import Iterable, Mapping
from typing import Any, cast

from tqdm.auto import tqdm

from src.db import GraphDatabase, GraphNode, MultiVectorRecord
from src.llm import BaseLanguageModel, StructuredOutput

from ..encoding import BaseEncoder
from ..entity_matching import BaseEntityMatcher
from .base import BaseIndexer, IndexRecord


class LiteRAGIndexer(BaseIndexer):
    """Extract and index chunks, entities, and relationships."""

    def __init__(
        self,
        records: Iterable[IndexRecord],
        database: GraphDatabase,
        encoder: BaseEncoder,
        language_model: BaseLanguageModel,
        entity_matcher: BaseEntityMatcher,
        chunk_size: int = 1200,
        chunk_overlap: int = 100,
        extraction_batch_size: int = 16,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")
        if extraction_batch_size <= 0:
            raise ValueError("extraction_batch_size must be positive")
        self.records = records
        self._database = database
        self.encoder = encoder
        self.language_model = language_model
        self.entity_matcher = entity_matcher
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.extraction_batch_size = extraction_batch_size

    @property
    def database(self) -> GraphDatabase:
        """Return the graph database populated by this indexer."""
        return self._database

    def index(self) -> int:
        """Chunk records, extract graph facts, and index all representations."""
        chunks = self._chunks()
        entities = self.database.list_nodes("entity")
        vector_records: list[tuple[str, str, dict[str, Any]]] = []
        for offset in tqdm(
            range(0, len(chunks), self.extraction_batch_size),
            desc="Extracting LightRAG graph",
            unit="batch",
        ):
            batch = chunks[offset : offset + self.extraction_batch_size]
            prompts = [self._extraction_prompt(chunk[1]) for chunk in batch]
            extractions = tuple(self._extract(prompt) for prompt in prompts)
            for chunk, extraction in zip(batch, extractions, strict=True):
                self._index_extraction(chunk, extraction, entities, vector_records)
        self._index_vectors(vector_records)
        return len(chunks)

    def load(self) -> None:
        """Validate that the graph index exists."""
        if not self.database.is_indexed():
            raise KeyError(f"index does not exist: {self.database.name}")

    def load_or_index(self) -> int:
        """Create the graph only when its named index is absent."""
        if self.database.is_indexed():
            return 0
        return self.index()

    def _chunks(self) -> list[tuple[str, str, dict[str, Any]]]:
        chunks: list[tuple[str, str, dict[str, Any]]] = []
        step = self.chunk_size - self.chunk_overlap
        for record in self.records:
            document_id = record.get("id")
            text = record.get("text")
            if not isinstance(document_id, str) or not document_id:
                raise ValueError("record field 'id' must be a non-empty string")
            if not isinstance(text, str):
                raise TypeError("record field 'text' must be a string")
            metadata = {
                key: value for key, value in record.items() if key not in {"id", "text"}
            }
            for position, start in enumerate(range(0, len(text), step)):
                content = text[start : start + self.chunk_size].strip()
                if not content:
                    continue
                chunk_id = f"chunk:{document_id}:{position}"
                chunk_metadata = {
                    **metadata,
                    "kind": "chunk",
                    "source_document_id": document_id,
                }
                chunks.append((chunk_id, content, chunk_metadata))
                if start + self.chunk_size >= len(text):
                    break
        return chunks

    def _index_extraction(
        self,
        chunk: tuple[str, str, dict[str, Any]],
        extraction: StructuredOutput,
        entities: list[GraphNode],
        vector_records: list[tuple[str, str, dict[str, Any]]],
    ) -> None:
        chunk_id, content, metadata = chunk
        self.database.upsert_node(chunk_id, "chunk", chunk_id, content, metadata)
        vector_records.append((chunk_id, content, metadata))
        entity_ids: dict[str, str] = {}
        raw_entities = extraction.get("entities", [])
        if isinstance(raw_entities, list):
            for raw_value in cast(list[object], raw_entities):
                value = raw_value
                if not isinstance(value, Mapping):
                    continue
                entity = cast(Mapping[str, object], value)
                name = entity.get("name")
                if not isinstance(name, str) or not name.strip():
                    continue
                description = str(entity.get("description", "")).strip()
                entity_type = str(entity.get("type", "unknown")).strip()
                entity_id = self._upsert_entity(
                    name, description, entity_type, chunk_id, entities, vector_records
                )
                entity_ids[self._key(name)] = entity_id
        raw_relationships = extraction.get("relationships", [])
        if isinstance(raw_relationships, list):
            for value in cast(list[object], raw_relationships):
                if isinstance(value, Mapping):
                    self._upsert_relationship(
                        cast(Mapping[str, object], value),
                        chunk_id,
                        entity_ids,
                        entities,
                        vector_records,
                    )

    def _upsert_entity(
        self,
        name: str,
        description: str,
        entity_type: str,
        chunk_id: str,
        entities: list[GraphNode],
        vector_records: list[tuple[str, str, dict[str, Any]]],
    ) -> str:
        match = self.entity_matcher.match(name, entities)
        if match is None:
            entity_id = f"entity:{self._digest(self._key(name))}"
            merged_description = description
            metadata: dict[str, Any] = {
                "kind": "entity",
                "entity_type": entity_type,
                "chunk_ids": [chunk_id],
            }
            node: GraphNode = {
                "id": entity_id,
                "kind": "entity",
                "name": name.strip(),
                "description": merged_description,
                "metadata": metadata,
            }
            entities.append(node)
        else:
            entity_id = cast(str, match["id"])
            old_description = str(match.get("description", ""))
            merged_description = self._merge_text(old_description, description)
            metadata = dict(cast(dict[str, Any], match.get("metadata", {})))
            chunk_ids = list(cast(list[str], metadata.get("chunk_ids", [])))
            if chunk_id not in chunk_ids:
                chunk_ids.append(chunk_id)
            metadata["chunk_ids"] = chunk_ids
            match["description"] = merged_description
            match["metadata"] = metadata
        self.database.upsert_node(
            entity_id, "entity", name.strip(), merged_description, metadata
        )
        vector_records.append(
            (
                entity_id,
                f"{name.strip()}: {merged_description}".strip(),
                metadata,
            )
        )
        return entity_id

    def _upsert_relationship(
        self,
        value: Mapping[str, object],
        chunk_id: str,
        entity_ids: dict[str, str],
        entities: list[GraphNode],
        vector_records: list[tuple[str, str, dict[str, Any]]],
    ) -> None:
        source = value.get("source")
        target = value.get("target")
        if not isinstance(source, str) or not isinstance(target, str):
            return
        source_id = entity_ids.get(self._key(source)) or self._upsert_entity(
            source, "", "unknown", chunk_id, entities, vector_records
        )
        target_id = entity_ids.get(self._key(target)) or self._upsert_entity(
            target, "", "unknown", chunk_id, entities, vector_records
        )
        description = str(value.get("description", "")).strip()
        raw_keywords = value.get("keywords", [])
        keywords = (
            tuple(
                str(keyword).strip()
                for keyword in cast(list[object], raw_keywords)
                if str(keyword).strip()
            )
            if isinstance(raw_keywords, list)
            else ()
        )
        raw_weight = value.get("weight", 1.0)
        weight = float(raw_weight) if isinstance(raw_weight, (int, float)) else 1.0
        edge_key = f"{source_id}|{target_id}|{description}"
        edge_id = f"edge:{self._digest(edge_key)}"
        metadata = {"kind": "relationship", "chunk_ids": [chunk_id]}
        self.database.upsert_edge(
            edge_id,
            source_id,
            target_id,
            description,
            keywords,
            weight,
            metadata,
        )
        relation_content = " ".join((*keywords, description)).strip()
        vector_records.append((f"relationship:{edge_id}", relation_content, metadata))

    def _index_vectors(
        self, records: list[tuple[str, str, dict[str, Any]]]
    ) -> None:
        contents = [content for _, content, _ in records]
        encoded = self.encoder.encode_documents(contents)
        if len(encoded) != len(records):
            raise ValueError("encoder returned an unexpected number of documents")
        vector_records: list[MultiVectorRecord] = [
            (document_id, content, vectors, metadata)
            for (document_id, content, metadata), vectors in zip(
                records, encoded, strict=True
            )
        ]
        self.database.index_vectors_many(vector_records)

    def _extract(self, prompt: str) -> StructuredOutput:
        try:
            return self.language_model.generate_structured(prompt)
        except (TypeError, ValueError, RuntimeError):
            return {"entities": [], "relationships": []}

    @staticmethod
    def _extraction_prompt(content: str) -> str:
        return (
            "Extract a knowledge graph from the text. Return JSON with arrays "
            "'entities' and 'relationships'. Each entity has name, type, and "
            "description. Each relationship has source, target, description, "
            "keywords (array), and weight (number).\n\nText:\n"
            f"{content}"
        )

    @staticmethod
    def _key(value: str) -> str:
        return " ".join(value.casefold().split())

    @staticmethod
    def _digest(value: str) -> str:
        return hashlib.sha256(value.encode()).hexdigest()[:20]

    @staticmethod
    def _merge_text(first: str, second: str) -> str:
        if not first:
            return second
        if not second or second in first:
            return first
        return f"{first}\n{second}"
