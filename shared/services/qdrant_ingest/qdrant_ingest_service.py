"""Qdrant ingest: 2-step Markdown chunking + embedding + upsert.

Step 1 - _sanitize_headings: truncate heading lines > _MAX_HEADING_LEN chars.
Step 2 - MarkdownHeaderTextSplitter: heading levels detected dynamically.
Step 3 - RecursiveCharacterTextSplitter: sub-chunk sections > 900 chars.
Point IDs - UUID v5 deterministic: uuid5(NAMESPACE_DNS, "{source_id}:{version_num}:{i}")
Old points - archived via filter (source_id + status=active) before upsert.
Payload    - section_path: breadcrumb "h1 > h2 > h3" for display.
           - section_root: ASCII slug of h1 for exact-match filtering in dashboard.
Vectors    - "dense": semantic embedding (qwen3-embedding or configured model).
           - "sparse": BM25 keyword weights via FastEmbed Qdrant/bm25.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from uuid import uuid5, NAMESPACE_DNS

from fastembed import SparseTextEmbedding
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, FieldCondition, Filter, FilterSelector, MatchValue, PointStruct,
    SparseVector, VectorParams,
)

from shared.core.embedding import embed_documents
from shared.repository.qdrant.base import set_payload, upsert

from app_modules.qdrant_ingestor.setting import QDRANT_VECTOR_SIZE

_bm25 = SparseTextEmbedding(model_name="Qdrant/bm25")

logger = logging.getLogger(__name__)

_MAX_HEADING_LEN = 120

_sub_splitter = RecursiveCharacterTextSplitter(
    chunk_size=900,
    chunk_overlap=150,
    separators=["\n\n", "\n", ". ", ", ", "! ", "? ", " "],
)


def _sanitize_headings(content: str) -> str:
    """Truncate heading lines whose text exceeds _MAX_HEADING_LEN chars.

    Prevents user-pasted paragraphs in headings from polluting metadata and
    skewing embedding vectors.
    """
    lines = []
    for line in content.splitlines():
        m = re.match(r'^(#{1,6}\s+)(.*)', line)
        if m:
            prefix, text = m.group(1), m.group(2)
            if len(text) > _MAX_HEADING_LEN:
                text = text[:_MAX_HEADING_LEN].rstrip() + "…"
            line = prefix + text
        lines.append(line)
    return "\n".join(lines)


def _detect_headers(content: str) -> list[tuple[str, str]]:
    """Return headers_to_split_on using only heading levels present in content."""
    used_levels: set[int] = set()
    for line in content.splitlines():
        m = re.match(r'^(#{1,6})\s', line)
        if m:
            used_levels.add(len(m.group(1)))
    if not used_levels:
        return [("#", "h1")]  # fallback so splitter has at least one level
    return [("#" * lvl, f"h{lvl}") for lvl in sorted(used_levels)]


def _slugify(text: str) -> str:
    """Convert Vietnamese text to ASCII slug, VD: 'Chính sách nghỉ phép' → 'chinh-sach-nghi-phep'."""
    nfd = unicodedata.normalize("NFD", text)
    ascii_only = "".join(c for c in nfd if unicodedata.category(c) != "Mn")
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", ascii_only).strip("-").lower()
    return slug[:100]


def _build_section_path(meta: dict, header_keys: list[str]) -> str:
    """Build breadcrumb from heading metadata keys actually present in this document.

    header_keys comes from _detect_headers() so only levels that exist in the
    file are included - no hardcoded h1-h6 assumption.
    Example: "Quy trình nhập hàng > Kiểm tra đơn hàng > Chi tiết bước 1"
    """
    parts = [meta[k] for k in header_keys if meta.get(k)]
    return (" > ".join(parts))[:300]


def _point_id(source_id: str, version_num: int, i: int) -> str:
    return str(uuid5(NAMESPACE_DNS, f"{source_id}:{version_num}:{i}"))


def _ensure_collection(client: QdrantClient, collection_name: str, vector_size: int):
    """Create collection if it was deleted after startup."""
    existing = {c.name for c in client.get_collections().collections}
    if collection_name not in existing:
        logger.warning(f"Collection '{collection_name}' missing - recreating (size={vector_size}) ...")
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        logger.info(f"Collection '{collection_name}' recreated")


def run_qdrant_ingest(
    client: QdrantClient,
    collection_name: str,
    source_id: str,
    file_name: str,
    file_content: str,
    permission: str,
    version_num: int,
) -> int:
    """Run the full ingest pipeline. Returns chunk_count. Raises on error."""
    logger.info(f"run_qdrant_ingest: start - {source_id} v{version_num} file={file_name}")

    # Guard: recreate collection if deleted while service was running
    _ensure_collection(client, collection_name, QDRANT_VECTOR_SIZE)

    # --- soft-delete: archive all active points for this source_id -----------
    # Uses filter instead of explicit IDs so SKIP versions (no Qdrant points)
    # don't cause 404 errors.
    archive_filter = FilterSelector(filter=Filter(must=[
        FieldCondition(key="source_id", match=MatchValue(value=source_id)),
        FieldCondition(key="status", match=MatchValue(value="active")),
    ]))
    set_payload(client, collection_name, {"status": "archived"}, archive_filter)
    logger.info(f"run_qdrant_ingest: archived existing active points for {source_id}")

    # --- preprocess + chunk --------------------------------------------------
    file_content = _sanitize_headings(file_content)
    headers = _detect_headers(file_content)
    header_keys = [key for _, key in headers]
    logger.info(f"run_qdrant_ingest: detected heading levels {header_keys}")
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers,
        strip_headers=False,
    )
    section_docs = header_splitter.split_text(file_content)
    logger.info(f"run_qdrant_ingest: {len(section_docs)} sections after heading split")
    chunks = _sub_splitter.split_documents(section_docs)
    chunks = [c for c in chunks if c.page_content.strip()]
    logger.info(f"run_qdrant_ingest: {len(chunks)} chunks after sub-split + filter")

    if not chunks:
        logger.warning(f"run_qdrant_ingest: no chunks produced for {source_id}")
        return 0

    # --- embed ---------------------------------------------------------------
    logger.info(f"run_qdrant_ingest: embedding {len(chunks)} chunks ...")
    texts        = [c.page_content for c in chunks]
    vectors      = embed_documents(texts)
    sparse_vecs  = list(_bm25.embed(texts))
    logger.info(f"run_qdrant_ingest: embedding done - dense dim={len(vectors[0]) if vectors else 0}")

    # --- build points --------------------------------------------------------
    points = []
    for i, (chunk, vector, sv) in enumerate(zip(chunks, vectors, sparse_vecs)):
        meta = chunk.metadata
        points.append(PointStruct(
            id=_point_id(source_id, version_num, i),
            vector={
                "dense":  vector,
                "sparse": SparseVector(
                    indices=sv.indices.tolist(),
                    values=sv.values.tolist(),
                ),
            },
            payload={
                "source_id":    source_id,
                "file_name":    file_name,
                "version_num":  version_num,
                "chunk_id":     i,
                "permission":   permission,
                # "h1": meta.get("h1"),
                # "h2": meta.get("h2"),
                # "h3": meta.get("h3"),
                # "h4": meta.get("h4"),
                # "h5": meta.get("h5"),
                # "h6": meta.get("h6"),
                "section_path": _build_section_path(meta, header_keys),
                "section_root": _slugify(meta[header_keys[0]]) if header_keys and meta.get(header_keys[0]) else None,
                "page_content": chunk.page_content,
                "content_type": "text",
                "language":     "vi",
                "status":       "active",
            },
        ))

    # --- upsert --------------------------------------------------------------
    upsert(client, collection_name, points)
    logger.info(f"Upserted {len(points)} points for {source_id} v{version_num}")
    return len(points)
