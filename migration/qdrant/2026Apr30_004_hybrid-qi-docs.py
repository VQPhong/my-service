"""Migration 004 - Recreate qi_docs with named vectors (dense + sparse BM25).

Tại sao: Hybrid search yêu cầu collection có cả dense vector (semantic)
và sparse vector (BM25 keyword). Collection cũ chỉ có unnamed dense vector.

CẢNH BÁO: Migration này XÓA và tạo lại collection qi_docs.
Toàn bộ dữ liệu đã ingest sẽ bị mất - phải re-ingest sau khi migration xong.

Sau khi chạy:
  1. Re-ingest tất cả tài liệu qua qdrant_ingestor
  2. Kiểm tra hybrid search hoạt động đúng
"""
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, SparseVectorParams, SparseIndexParams,
)


COLLECTION = "qi_docs"


def run(params: dict) -> None:
    client = QdrantClient(url=params["url"], api_key=params.get("api_key"))
    vector_size = params["vector_size"]

    existing = {c.name for c in client.get_collections().collections}

    if COLLECTION in existing:
        print(f"  DELETE '{COLLECTION}' - xóa collection cũ (chỉ có dense vector)")
        client.delete_collection(COLLECTION)

    client.create_collection(
        collection_name=COLLECTION,
        vectors_config={
            "dense": VectorParams(size=vector_size, distance=Distance.COSINE),
        },
        sparse_vectors_config={
            "sparse": SparseVectorParams(
                index=SparseIndexParams(on_disk=False),
            ),
        },
    )
    print(f"  CREATE '{COLLECTION}' - dense({vector_size}d COSINE) + sparse(BM25)")
    print()
    print("  QUAN TRỌNG: Re-ingest toàn bộ tài liệu để sinh sparse vectors.")
    print("Migration 004 hoàn thành.")
