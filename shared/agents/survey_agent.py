from __future__ import annotations

import json
import logging

from shared.agents.base_agent import BaseAgent
from shared.agents.context import AgentContext

logger = logging.getLogger(__name__)

_DRAFT_FIELDS = ("title", "goal", "current_process", "expected_process", "department", "priority")


class SurveyProposalAgent(BaseAgent):
    """One-turn survey agent - delegates to survey_service.py, no ReAct loop.

    ctx.state keys:  username, session_id, draft (dict), stall_count, prev_issue_keys (list)
    ctx.connections: "postgres" (required), "qdrant" (optional), "falkor" (optional)
    ctx.result:      JSON string matching SurveyChatResponse schema
    """

    DESCRIPTION = "Thu thập và làm rõ yêu cầu phần mềm từ người dùng qua hội thoại"

    def run(self, ctx: AgentContext, ollama_client, model: str) -> AgentContext:
        from shared.services.software_proposal import survey_service as ss

        pg     = ctx.connections.get("postgres")
        qdrant = ctx.connections.get("qdrant")
        falkor = ctx.connections.get("falkor")

        username        = ctx.state["username"]
        session_id      = ctx.state["session_id"]
        draft_dict      = ctx.state.get("draft", {})
        stall_count     = ctx.state.get("stall_count", 0)
        prev_issue_keys = set(ctx.state.get("prev_issue_keys", []))
        department      = draft_dict.get("department", "")

        history  = ss.load_history(pg, username)            if pg                     else []
        similar  = ss.search_similar_proposals(qdrant, department) if qdrant and department else []
        patterns = ss.get_dept_patterns(falkor, department) if falkor and department   else []

        turn_index = len(history)
        if pg:
            ss.save_turn(pg, username, session_id, turn_index, "user", ctx.user_input)

        memory_ctx = ss.build_memory_context(username, history, similar, patterns, department)
        result     = ss.call_survey_llm(ollama_client, model, draft_dict, ctx.user_input, memory_ctx)

        raw_updated  = result.get("updated_draft", {})
        updated_dict = dict(draft_dict)
        changed: list[str] = []
        for field in _DRAFT_FIELDS:
            val = raw_updated.get(field)
            if val is not None and str(val).strip():
                new_val = str(val).strip()
                if updated_dict.get(field) != new_val:
                    changed.append(field)
                updated_dict[field] = new_val

        quality_issues = result.get("quality_issues", {})

        try:
            from app_modules.survey_proposal.setting import STALL_THRESHOLD
        except ImportError:
            STALL_THRESHOLD = 3

        new_stall, new_prev_keys, loop_detected = ss.detect_loop(
            changed, quality_issues, prev_issue_keys, stall_count, STALL_THRESHOLD
        )
        agent_response = result.get("response_to_user", "")

        if pg:
            ss.save_turn(pg, username, session_id, turn_index + 1, "agent", agent_response)

        ctx.result = json.dumps({
            "updated_draft":    updated_dict,
            "quality_issues":   quality_issues,
            "next_action":      result.get("next_action", "ask"),
            "response_to_user": agent_response,
            "stall_count":      new_stall,
            "prev_issue_keys":  list(new_prev_keys),
            "loop_detected":    loop_detected,
            "loop_issues":      quality_issues if loop_detected else {},
        }, ensure_ascii=False)
        return ctx
