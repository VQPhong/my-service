"""ag_agents Qdrant collection - ensure, seed, and semantic routing."""
from __future__ import annotations

import logging

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from shared.core.embedding import embed_query

logger = logging.getLogger(__name__)

_AG_AGENTS_COLLECTION = "ag_agents"


def ensure_ag_agents_collection(client: QdrantClient, vector_size: int) -> None:
    existing = {c.name for c in client.get_collections().collections}
    if _AG_AGENTS_COLLECTION not in existing:
        client.create_collection(
            collection_name = _AG_AGENTS_COLLECTION,
            vectors_config  = VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        logger.info(f"Created collection '{_AG_AGENTS_COLLECTION}'")


def seed_ag_agents(client: QdrantClient) -> None:
    """Upsert one point per agent from AGENT_REGISTRY. Safe to call on every startup."""
    from shared.agents.registry import AGENT_REGISTRY

    points = []
    for idx, (agent_type, agent_cls) in enumerate(AGENT_REGISTRY.items()):
        description = getattr(agent_cls, "DESCRIPTION", "") or agent_type
        points.append(PointStruct(
            id      = idx,
            vector  = embed_query(description),
            payload = {"agent_type": agent_type, "description": description},
        ))

    if points:
        client.upsert(collection_name=_AG_AGENTS_COLLECTION, points=points)
        logger.info(f"Seeded {len(points)} agent(s) into '{_AG_AGENTS_COLLECTION}'")


def resolve_agent_type(
    client: QdrantClient,
    user_input: str,
    score_threshold: float = 0.5,
    default: str = "skill",
) -> str:
    """Semantic search ag_agents → return best-matching agent_type."""
    try:
        results = client.query_points(
            collection_name = _AG_AGENTS_COLLECTION,
            query           = embed_query(user_input),
            limit           = 1,
            score_threshold = score_threshold,
            with_payload    = True,
        )
        if results.points:
            agent_type = results.points[0].payload["agent_type"]
            logger.info(f"resolve_agent_type: '{user_input[:60]}' → '{agent_type}' (score={results.points[0].score:.2f})")
            return agent_type
    except Exception as e:
        logger.warning(f"resolve_agent_type failed: {e}")

    logger.info(f"resolve_agent_type: no match → default='{default}'")
    return default
