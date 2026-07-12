"""AGENT_REGISTRY - imported by both router and worker_ticks to avoid circular dependency."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from shared.agents.base_agent import BaseAgent

# Populated after agent classes are defined
AGENT_REGISTRY: dict[str, type["BaseAgent"]] = {}


def _register() -> None:
    from shared.agents.skill_agent import SkillAgent
    from shared.agents.survey_agent import SurveyProposalAgent
    from shared.agents.chatbot_rag_agent import ChatbotRAGAgent

    AGENT_REGISTRY["skill"]            = SkillAgent
    AGENT_REGISTRY["survey_proposal"]  = SurveyProposalAgent
    AGENT_REGISTRY["chatbot_rag"]      = ChatbotRAGAgent


_register()
