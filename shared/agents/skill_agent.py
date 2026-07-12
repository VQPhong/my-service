from __future__ import annotations

import logging

from shared.agents.context import AgentContext
from shared.agents.react_agent import ReActAgent
from shared.agents.tools.base_tool import BaseTool
from shared.agents.tools.skill_tool import SkillTool

logger = logging.getLogger(__name__)


class SkillAgent(ReActAgent):
    """General-purpose agent: searches qi_skills Qdrant → builds tool list dynamically."""

    DESCRIPTION = "Tra cứu thông tin, thực hiện tác vụ tổng hợp qua các công cụ có sẵn"

    # TODO: Load prompt từ database theo agent_type + locale
    _SYSTEM_PROMPT = """\
Bạn là trợ lý AI. Dùng các tool được cung cấp để trả lời yêu cầu của người dùng.
Nếu không có tool phù hợp, trả lời dựa trên kiến thức có sẵn.
Luôn trả lời bằng tiếng Việt."""

    def system_prompt(self, ctx: AgentContext) -> str:
        return self._SYSTEM_PROMPT

    def get_tools(self, ctx: AgentContext) -> dict[str, BaseTool]:
        qdrant = ctx.connections.get("qdrant")
        if qdrant is None:
            logger.warning("[SkillAgent] get_tools: qdrant connection is None - no tools available")
            return {}

        try:
            from shared.core.setting_common import QDRANT_SKILLS_COLLECTION
            from shared.schemas.agent_skill.models import SkillSearchDto
            from shared.services.agent_skill.skill_service import search_skills

            dto = SkillSearchDto(
                query           = ctx.user_input,
                permission      = ctx.permission or None,
                limit           = 5,
                score_threshold = 0.2,
            )
            logger.info(
                f"[SkillAgent] get_tools: searching collection='{QDRANT_SKILLS_COLLECTION}' "
                f"query='{ctx.user_input[:80]}' permission={ctx.permission!r} threshold={dto.score_threshold}"
            )
            skills = search_skills(qdrant, QDRANT_SKILLS_COLLECTION, dto)

            if not skills:
                logger.warning("[SkillAgent] get_tools: no skills found (empty result - check score_threshold or collection data)")
            else:
                for s in skills:
                    logger.info(f"[SkillAgent] get_tools: found skill '{s.name}' score={s.score:.3f}")

            return {s.name: SkillTool(s) for s in skills}
        except Exception as e:
            logger.warning(f"[SkillAgent] get_tools failed: {e}", exc_info=True)
            return {}
