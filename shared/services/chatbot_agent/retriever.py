"""Retriever abstraction for chatbot_agent.

Agent must NOT import QdrantClient or access Qdrant payload fields directly.
All Qdrant interaction goes through QdrantRetriever.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field

from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

from shared.repository.qdrant.base import hybrid_search, search, scroll

_bm25 = SparseTextEmbedding(model_name="Qdrant/bm25")


@dataclass
class DocumentChunk:
    file_name:   str
    heading:     str    # "h1 > h2 > h3" from section_path payload field
    content:     str
    score:       float
    chunk_id:    int = -1         # sequential index within document
    source_id:   str = ""
    version_num: int = 0
    vector:      list[float] | None = field(default=None, repr=False)  # dense embedding, used by MMR


class Retriever(ABC):
    @abstractmethod
    def search(
        self,
        query_vector:  list[float],
        query_text:    str,
        permissions:   list[str],
        file_names:    list[str] | None = None,
        with_vectors:  bool = False,
        candidate_k:   int | None = None,
    ) -> list[DocumentChunk]: ...


class QdrantRetriever(Retriever):
    def __init__(
        self,
        qdrant_client:   QdrantClient,
        collection:      str,
        top_k:           int,
        score_threshold: float,
        neighbor_window: int = 0,
        hybrid:          bool = True,
    ):
        self._client          = qdrant_client
        self._collection      = collection
        self._top_k           = top_k
        self._threshold       = score_threshold
        self._neighbor_window = neighbor_window
        self._hybrid          = hybrid

    def search(
        self,
        query_vector:  list[float],
        query_text:    str,
        permissions:   list[str],
        file_names:    list[str] | None = None,
        with_vectors:  bool = False,
        candidate_k:   int | None = None,
    ) -> list[DocumentChunk]:
        """Return chunks for the query. candidate_k overrides top_k (used for reranking oversample)."""
        limit = candidate_k or self._top_k

        must: list = [
            FieldCondition(key="permission", match=MatchAny(any=permissions)),
            FieldCondition(key="status",     match=MatchValue(value="active")),
        ]
        if file_names:
            must.append(FieldCondition(key="file_name", match=MatchAny(any=file_names)))

        query_filter = Filter(must=must)

        if self._hybrid:
            sv     = next(_bm25.embed([query_text]))
            points = hybrid_search(
                self._client, self._collection,
                dense_vector=query_vector,
                sparse_indices=sv.indices.tolist(),
                sparse_values=sv.values.tolist(),
                limit=limit,
                score_threshold=self._threshold,
                query_filter=query_filter,
                with_vectors=with_vectors,
            )
        else:
            points = search(
                self._client, self._collection,
                vector=query_vector,
                limit=limit,
                score_threshold=self._threshold,
                query_filter=query_filter,
                with_vectors=with_vectors,
            )

        semantic = [self._to_chunk(p, with_vectors) for p in points]

        if not self._neighbor_window or not semantic:
            return semantic

        neighbors = self._fetch_neighbors(semantic, file_names)

        seen             = {(c.source_id, c.version_num, c.chunk_id) for c in semantic}
        unique_neighbors = [c for c in neighbors
                            if (c.source_id, c.version_num, c.chunk_id) not in seen]

        all_chunks = semantic + unique_neighbors

        # Sort: docs with highest-scoring semantic hit first; within each doc, reading order
        doc_max_score: dict[tuple, float] = defaultdict(float)
        for c in all_chunks:
            key = (c.source_id, c.version_num)
            if c.score > doc_max_score[key]:
                doc_max_score[key] = c.score

        all_chunks.sort(key=lambda c: (
            -doc_max_score[(c.source_id, c.version_num)],
            c.chunk_id,
        ))
        return all_chunks

    def _fetch_neighbors(
        self,
        chunks:     list[DocumentChunk],
        file_names: list[str] | None = None,
    ) -> list[DocumentChunk]:
        groups: dict[tuple, set[int]] = defaultdict(set)
        for c in chunks:
            if c.chunk_id >= 0 and c.source_id:
                groups[(c.source_id, c.version_num)].add(c.chunk_id)

        neighbors: list[DocumentChunk] = []
        for (source_id, version_num), fetched_ids in groups.items():
            neighbor_ids: set[int] = set()
            for cid in fetched_ids:
                for delta in range(1, self._neighbor_window + 1):
                    if cid - delta >= 0:
                        neighbor_ids.add(cid - delta)
                    neighbor_ids.add(cid + delta)
            neighbor_ids -= fetched_ids

            if not neighbor_ids:
                continue

            scroll_must = [
                FieldCondition(key="source_id",   match=MatchValue(value=source_id)),
                FieldCondition(key="version_num", match=MatchValue(value=version_num)),
                FieldCondition(key="chunk_id",    match=MatchAny(any=list(neighbor_ids))),
                FieldCondition(key="status",      match=MatchValue(value="active")),
            ]
            if file_names:
                scroll_must.append(FieldCondition(key="file_name", match=MatchAny(any=file_names)))

            points = scroll(
                self._client, self._collection,
                scroll_filter=Filter(must=scroll_must),
                limit=len(neighbor_ids) + 2,
            )
            neighbors.extend(self._to_neighbor_chunk(p) for p in points)

        return neighbors

    @staticmethod
    def _to_chunk(point, with_vectors: bool = False) -> DocumentChunk:
        p      = point.payload
        vector = None
        if with_vectors and hasattr(point, "vector") and point.vector:
            v = point.vector
            vector = v.get("dense") if isinstance(v, dict) else v
        return DocumentChunk(
            file_name=p.get("file_name", ""),
            heading=p.get("section_path", ""),
            content=p.get("page_content", ""),
            score=point.score,
            chunk_id=p.get("chunk_id", -1),
            source_id=p.get("source_id", ""),
            version_num=p.get("version_num", 0),
            vector=vector,
        )

    @staticmethod
    def _to_neighbor_chunk(point) -> DocumentChunk:
        p = point.payload
        return DocumentChunk(
            file_name=p.get("file_name", ""),
            heading=p.get("section_path", ""),
            content=p.get("page_content", ""),
            score=0.0,
            chunk_id=p.get("chunk_id", -1),
            source_id=p.get("source_id", ""),
            version_num=p.get("version_num", 0),
        )
