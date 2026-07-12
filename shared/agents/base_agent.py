from __future__ import annotations

from abc import ABC, abstractmethod

from shared.agents.context import AgentContext


class BaseAgent(ABC):
    """Contract only - each subclass defines its own execution strategy."""

    # Override with a human-readable description for semantic routing (ag_agents collection)
    DESCRIPTION: str = ""

    @abstractmethod
    def run(self, ctx: AgentContext, ollama_client, model: str) -> AgentContext:
        # TODO: Load system prompt từ database theo agent_type + locale (Phase N)
        ...
