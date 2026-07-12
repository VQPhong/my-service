"""FalkorDB graph operations for document versioning.

Graph model:
    (:Document {source_id, file_name, permission, created_at, updated_at})
        -[:HAS_VERSION]-> (:Version {source_id, version_num, status, chunk_count, ingest_time})
            -[:HAS_CHUNK {order}]-> (:Chunk {qdrant_point_id, source_id, version_num,
                                              chunk_id, h1..h6, content_preview})
    (:Chunk) -[:NEXT]-> (:Chunk)   (sequential order within a Version)
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import falkordb

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def upsert_document_version(
    graph: falkordb.Graph,
    source_id: str,
    file_name: str,
    permission: str,
    version_num: int,
    chunk_count: int,
    qdrant_points: list[Any] | None = None,
):
    """Upsert Document + Version nodes, archive old active version, create Chunk nodes."""
    now = _now_iso()
    graph_name = graph.name if hasattr(graph, "name") else "?"
    logger.info(
        f"FalkorDB [{graph_name}]: writing Document+Version for "
        f"{source_id} v{version_num} ({chunk_count} chunks)"
    )

    # 1. MERGE Document
    r1 = graph.query(
        """
        MERGE (d:Document {source_id: $sid})
        ON CREATE SET d.file_name   = $fname,
                      d.permission  = $perm,
                      d.created_at  = $now,
                      d.updated_at  = $now
        ON MATCH  SET d.file_name   = $fname,
                      d.permission  = $perm,
                      d.updated_at  = $now
        """,
        {"sid": source_id, "fname": file_name, "perm": permission, "now": now},
    )
    logger.info(f"FalkorDB MERGE Document: nodes_created={r1.nodes_created}")

    # 2. Archive previous active Version (if any)
    graph.query(
        """
        MATCH (d:Document {source_id: $sid})-[:HAS_VERSION]->(v:Version {status: "active"})
        WHERE v.version_num <> $vnum
        SET v.status = "archived"
        """,
        {"sid": source_id, "vnum": version_num},
    )

    # 3. MERGE Version (idempotent - safe on worker retry)
    r3 = graph.query(
        """
        MATCH (d:Document {source_id: $sid})
        MERGE (v:Version {source_id: $sid, version_num: $vnum})
        ON CREATE SET v.status      = "active",
                      v.chunk_count = $chunks,
                      v.ingest_time = $now
        ON MATCH  SET v.status      = "active",
                      v.chunk_count = $chunks,
                      v.ingest_time = $now
        WITH d, v
        MERGE (d)-[:HAS_VERSION]->(v)
        """,
        {"sid": source_id, "vnum": version_num, "chunks": chunk_count, "now": now},
    )
    logger.info(
        f"FalkorDB MERGE Version: nodes_created={r3.nodes_created} "
        f"relationships_created={r3.relationships_created}"
    )

    # 4. Create/update Chunk nodes if qdrant_points provided
    if qdrant_points:
        _upsert_chunks(graph, source_id, version_num, qdrant_points)

    logger.info(f"FalkorDB [{graph_name}]: done - {source_id} v{version_num}")


def _upsert_chunks(
    graph: falkordb.Graph,
    source_id: str,
    version_num: int,
    points: list[Any],
):
    """Upsert Chunk nodes + HAS_CHUNK edges + NEXT chain."""
    # Sort by chunk_id so NEXT edges follow document order
    sorted_points = sorted(points, key=lambda p: p.payload.get("chunk_id", 0))

    chunks_data = []
    for p in sorted_points:
        pl = p.payload or {}
        preview = (pl.get("page_content") or "")[:200]
        chunks_data.append({
            "point_id": str(p.id),
            "chunk_id": pl.get("chunk_id", 0),
            "h1": pl.get("h1"),
            "h2": pl.get("h2"),
            "h3": pl.get("h3"),
            "h4": pl.get("h4"),
            "h5": pl.get("h5"),
            "h6": pl.get("h6"),
            "content_preview": preview,
        })

    if not chunks_data:
        logger.warning(f"_upsert_chunks: no points to write for {source_id} v{version_num}")
        return

    # Batch upsert Chunk nodes + HAS_CHUNK edges
    r_chunks = graph.query(
        """
        MATCH (v:Version {source_id: $sid, version_num: $vnum})
        UNWIND $chunks AS c
        MERGE (ch:Chunk {qdrant_point_id: c.point_id})
        ON CREATE SET ch.source_id       = $sid,
                      ch.version_num     = $vnum,
                      ch.chunk_id        = c.chunk_id,
                      ch.h1              = c.h1,
                      ch.h2              = c.h2,
                      ch.h3              = c.h3,
                      ch.h4              = c.h4,
                      ch.h5              = c.h5,
                      ch.h6              = c.h6,
                      ch.content_preview = c.content_preview
        ON MATCH  SET ch.content_preview = c.content_preview
        WITH v, ch, c
        MERGE (v)-[:HAS_CHUNK {order: c.chunk_id}]->(ch)
        """,
        {"sid": source_id, "vnum": version_num, "chunks": chunks_data},
    )
    logger.info(
        f"FalkorDB Chunk upsert: nodes_created={r_chunks.nodes_created} "
        f"relationships_created={r_chunks.relationships_created}"
    )

    # Build NEXT chain between consecutive Chunk nodes
    r_next = graph.query(
        """
        MATCH (v:Version {source_id: $sid, version_num: $vnum})-[:HAS_CHUNK]->(ch)
        WITH ch ORDER BY ch.chunk_id
        WITH collect(ch) AS chunks
        UNWIND range(0, size(chunks)-2) AS i
        WITH chunks[i] AS c1, chunks[i+1] AS c2
        MERGE (c1)-[:NEXT]->(c2)
        """,
        {"sid": source_id, "vnum": version_num},
    )
    logger.info(
        f"FalkorDB NEXT edges: relationships_created={r_next.relationships_created}"
    )
