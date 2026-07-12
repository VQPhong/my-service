"""Migration 001 - khởi tạo các Qdrant collection ban đầu.

Collections:
  - qi_docs            : tài liệu nội bộ cho RAG
  - qi_skills          : skill registry cho Agent Gateway
  - sp_software_proposal: đề xuất phần mềm (software proposal)
"""
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams


def run(params: dict) -> None:
    client = QdrantClient(url=params["url"], api_key=params.get("api_key"))
    vector_size = params["vector_size"]

    collections_to_create = [
        ("qi_docs",              "Tài liệu nội bộ cho RAG (qdrant_ingestor)"),
        ("qi_skills",            "Skill registry cho Agent Gateway"),
        ("sp_software_proposal", "Software proposal registry"),
    ]

    existing = {c.name for c in client.get_collections().collections}

    for name, description in collections_to_create:
        if name in existing:
            print(f"  SKIP '{name}' - đã tồn tại")
        else:
            client.create_collection(
                collection_name = name,
                vectors_config  = VectorParams(size=vector_size, distance=Distance.COSINE),
            )
            print(f"  CREATE '{name}' - {description}")

    print("Migration 001 hoàn thành.")
