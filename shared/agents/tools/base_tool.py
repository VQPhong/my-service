from __future__ import annotations

from abc import ABC, abstractmethod

from shared.agents.context import AgentContext


class BaseTool(ABC):
    name:        str
    description: str
    parameters:  dict  # JSON Schema

    def to_schema(self) -> dict:
        return {"type": "function", "function": {
            "name":        self.name,
            "description": self.description,
            "parameters":  self.parameters,
        }}

    @abstractmethod
    def run(self, arguments: dict, ctx: AgentContext) -> str:
        """Return tool result as string. Raise → caught by ReAct loop, agent continues."""
        ...
