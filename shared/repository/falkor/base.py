"""
FalkorDB base query helpers - thin wrappers around falkordb.Graph operations.

Each function accepts an explicit `graph` parameter (falkordb.Graph) so
callers are not coupled to a specific connection instance.
"""
from __future__ import annotations

from typing import Any, Optional


def query(graph, cypher: str, params: Optional[dict[str, Any]] = None) -> list[dict]:
    """Execute a read Cypher query. Returns a list of result row dicts."""
    result = graph.query(cypher, params or {})
    if not result or not result.result_set:
        return []
    headers = result.header
    return [dict(zip(headers, row)) for row in result.result_set]


def execute(graph, cypher: str, params: Optional[dict[str, Any]] = None) -> None:
    """Execute a write Cypher statement (CREATE / MERGE / SET / DELETE)."""
    graph.query(cypher, params or {})
