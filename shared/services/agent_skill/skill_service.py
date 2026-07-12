"""Skill registry service - embed + upsert and semantic search.

Each skill is stored as a single Qdrant point in the `qi_skills` collection.
Point ID is deterministic (UUID v5 from skill name) so upserting the same name
overwrites the existing skill without creating duplicates.

Embedded text = name + description + example_prompts (joined).
This maximises semantic coverage for natural-language queries.
"""
from __future__ import annotations

import logging
from uuid import UUID, uuid5, NAMESPACE_DNS

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams

from shared.core.embedding import embed_query
from shared.core.setting_common import QDRANT_VECTOR_SIZE
from shared.repository.qdrant.base import search, upsert
from shared.schemas.agent_skill.models import SkillResult, SkillSearchDto, SkillUpsertDto

logger = logging.getLogger(__name__)


def _skill_point_id(name: str) -> UUID:
    return uuid5(NAMESPACE_DNS, f"skill:{name}")


def _embed_text(dto: SkillUpsertDto) -> list[float]:
    parts = [dto.name, dto.description]
    if dto.example_prompts:
        parts.extend(dto.example_prompts)
    text = "\n".join(parts)
    return embed_query(text)


def ensure_skills_collection(client: QdrantClient, collection: str) -> None:
    """Create the skills collection if it does not exist."""
    existing = {c.name for c in client.get_collections().collections}
    if collection not in existing:
        logger.info(f"Creating skills collection '{collection}' (size={QDRANT_VECTOR_SIZE}, COSINE)...")
        client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=QDRANT_VECTOR_SIZE, distance=Distance.COSINE),
        )
        logger.info(f"Skills collection '{collection}' created")


def upsert_skill(client: QdrantClient, collection: str, dto: SkillUpsertDto) -> UUID:
    """Embed and upsert a skill. Returns the skill_id (deterministic UUID v5)."""
    skill_id = _skill_point_id(dto.name)
    logger.info(f"upsert_skill: embedding '{dto.name}' ({len(dto.example_prompts)} example prompts)...")

    vector = _embed_text(dto)

    point = PointStruct(
        id=str(skill_id),
        vector=vector,
        payload={
            "name":                 dto.name,
            "description":          dto.description,
            "permission":           dto.permission,
            "api_url":              dto.api_url,
            "http_method":          dto.http_method,
            "payload_schema":       dto.payload_schema,
            "response_description": dto.response_description,
            "example_prompts":      dto.example_prompts,
            "is_active":            dto.is_active,
        },
    )
    upsert(client, collection, [point])
    logger.info(f"upsert_skill: done - skill_id={skill_id} name='{dto.name}'")
    return skill_id


def search_skills(client: QdrantClient, collection: str, dto: SkillSearchDto) -> list[SkillResult]:
    """Semantic search for skills matching a natural-language query."""
    logger.info(f"search_skills: query='{dto.query}' permission={dto.permission} limit={dto.limit}")

    query_vector = embed_query(dto.query)

    query_filter = None
    filters = [FieldCondition(key="is_active", match=MatchValue(value=True))]
    if dto.permission:
        filters.append(FieldCondition(key="permission", match=MatchValue(value=dto.permission)))
    query_filter = Filter(must=filters)

    hits = search(
        client,
        collection,
        vector=query_vector,
        limit=dto.limit,
        score_threshold=dto.score_threshold,
        query_filter=query_filter,
    )

    results = []
    for hit in hits:
        pl = hit.payload or {}
        results.append(SkillResult(
            skill_id=UUID(str(hit.id)),
            score=hit.score,
            name=pl.get("name", ""),
            description=pl.get("description", ""),
            permission=pl.get("permission", ""),
            api_url=pl.get("api_url", ""),
            http_method=pl.get("http_method", "GET"),
            payload_schema=pl.get("payload_schema", {}),
            response_description=pl.get("response_description", ""),
            example_prompts=pl.get("example_prompts", []),
            is_active=pl.get("is_active", True),
        ))

    logger.info(f"search_skills: {len(results)} results found")
    return results
