"""Migration 002 - tạo ag_agents collection cho Agent Gateway semantic routing.

Collection:
  - ag_agents: mỗi point là description của một agent, dùng để route user intent.

Sau khi tạo collection, seed dữ liệu từ AGENT_REGISTRY.
"""
import sys
import os

from ollama import Client as OllamaClient
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

# Thêm project root vào sys.path nếu chạy trực tiếp
_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _root not in sys.path:
    sys.path.insert(0, _root)


def run(params: dict) -> None:
    client      = QdrantClient(url=params["url"], api_key=params.get("api_key"))
    ollama      = OllamaClient(host=params["ollama_url"])
    vector_size = params["vector_size"]
    embed_model = params["embed_model"]

    collection = "ag_agents"
    existing   = {c.name for c in client.get_collections().collections}

    if collection in existing:
        print(f"  SKIP '{collection}' - đã tồn tại, chỉ re-seed dữ liệu")
    else:
        client.create_collection(
            collection_name = collection,
            vectors_config  = VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        print(f"  CREATE '{collection}'")

    # Seed từ AGENT_REGISTRY
    from shared.agents.registry import AGENT_REGISTRY

    points = []
    for idx, (agent_type, agent_cls) in enumerate(AGENT_REGISTRY.items()):
        description = getattr(agent_cls, "DESCRIPTION", "") or agent_type
        print(f"  Embedding agent '{agent_type}': {description[:60]}")
        resp   = ollama.embed(model=embed_model, input=description)
        vector = resp.embeddings[0]
        points.append(PointStruct(
            id      = idx,
            vector  = vector,
            payload = {"agent_type": agent_type, "description": description},
        ))

    client.upsert(collection_name=collection, points=points)
    print(f"  Seeded {len(points)} agent(s) vào '{collection}'")
    print("Migration 002 hoàn thành.")
