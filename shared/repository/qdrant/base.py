"""
Qdrant base query helpers - thin wrappers around QdrantClient operations.

Each function accepts an explicit `client` parameter so callers are not
coupled to a specific connection instance.
"""
from __future__ import annotations

from typing import Any, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FilterSelector, Prefetch, FusionQuery, Fusion, SparseVector


def upsert(client: QdrantClient, collection: str, points: list) -> None:
    """Upsert a list of PointStruct into the collection."""
    client.upsert(collection_name=collection, points=points)


def search(
    client: QdrantClient,
    collection: str,
    vector: list[float],
    limit: int = 10,
    score_threshold: Optional[float] = None,
    query_filter: Optional[Filter] = None,
    with_vectors: bool = False,
) -> list:
    """Return the top-k nearest points by dense vector similarity."""
    result = client.query_points(
        collection_name=collection,
        query=vector,
        limit=limit,
        score_threshold=score_threshold,
        query_filter=query_filter,
        with_payload=True,
        with_vectors=with_vectors,
    )
    return result.points


def hybrid_search(
    client: QdrantClient,
    collection: str,
    dense_vector: list[float],
    sparse_indices: list[int],
    sparse_values: list[float],
    limit: int = 10,
    score_threshold: Optional[float] = None,
    query_filter: Optional[Filter] = None,
    with_vectors: bool = False,
) -> list:
    """Hybrid search: dense (semantic) + sparse (BM25) fused via Reciprocal Rank Fusion."""
    result = client.query_points(
        collection_name=collection,
        prefetch=[
            Prefetch(query=dense_vector, using="dense", limit=limit * 2),
            Prefetch(
                query=SparseVector(indices=sparse_indices, values=sparse_values),
                using="sparse",
                limit=limit * 2,
            ),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=limit,
        score_threshold=score_threshold,
        query_filter=query_filter,
        with_payload=True,
        with_vectors=with_vectors,
    )
    return result.points


def scroll(
    client: QdrantClient,
    collection: str,
    scroll_filter: Optional[Filter] = None,
    limit: int = 100,
    with_payload: bool = True,
    with_vectors: bool = False,
) -> list:
    """Scroll all matching points (returns the points list, not the offset tuple)."""
    points, _ = client.scroll(
        collection_name=collection,
        scroll_filter=scroll_filter,
        limit=limit,
        with_payload=with_payload,
        with_vectors=with_vectors,
    )
    return points


def set_payload(
    client: QdrantClient,
    collection: str,
    payload: dict[str, Any],
    points_selector: FilterSelector | list,
) -> None:
    """Set payload fields on matching points (supports filter or explicit ID list)."""
    client.set_payload(
        collection_name=collection,
        payload=payload,
        points=points_selector,
    )


def delete(
    client: QdrantClient,
    collection: str,
    points_filter: Filter,
) -> None:
    """Delete all points matching the given filter."""
    client.delete(
        collection_name=collection,
        points_selector=FilterSelector(filter=points_filter),
    )
