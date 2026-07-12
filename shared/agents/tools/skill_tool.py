from __future__ import annotations

import json

import httpx

from shared.agents.context import AgentContext
from shared.agents.tools.base_tool import BaseTool
from shared.schemas.agent_skill.models import SkillResult


class SkillTool(BaseTool):
    """Wraps a SkillResult from Qdrant - calls api_url via http_method."""

    def __init__(self, skill: SkillResult):
        self.name        = skill.name
        self.description = skill.description
        self.parameters  = skill.payload_schema
        self._api_url    = skill.api_url
        self._method     = skill.http_method.upper()

    def run(self, arguments: dict, ctx: AgentContext) -> str:
        try:
            with httpx.Client(timeout=30) as client:
                if self._method in ("GET", "DELETE"):
                    r = client.request(self._method, self._api_url, params=arguments)
                else:
                    r = client.request(self._method, self._api_url, json=arguments)
            try:
                body = r.json()
            except Exception:
                body = r.text
            return json.dumps({"status_code": r.status_code, "body": body}, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"error": str(e)})
