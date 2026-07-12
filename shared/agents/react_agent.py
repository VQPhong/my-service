from __future__ import annotations

import logging
from abc import abstractmethod

from shared.agents.base_agent import BaseAgent
from shared.agents.context import AgentContext
from shared.agents.tools.base_tool import BaseTool

logger = logging.getLogger(__name__)


class ReActAgent(BaseAgent):
    """ReAct loop: LLM → check tool_calls → dispatch → feed result → repeat."""

    max_iterations: int = 10

    @abstractmethod
    def get_tools(self, ctx: AgentContext) -> dict[str, BaseTool]:
        """Return {name: tool}. Called once before the loop."""
        ...

    @abstractmethod
    def system_prompt(self, ctx: AgentContext) -> str: ...

    def run(self, ctx: AgentContext, ollama_client, model: str) -> AgentContext:
        tools        = self.get_tools(ctx)
        tool_schemas = [t.to_schema() for t in tools.values()]
        agent_name   = self.__class__.__name__

        logger.info(f"[{agent_name}] run: model={model} tools={list(tools.keys())} input='{ctx.user_input[:80]}'")

        ctx.messages = [
            {"role": "system", "content": self.system_prompt(ctx)},
            {"role": "user",   "content": ctx.user_input},
        ] + ctx.messages

        for iteration in range(self.max_iterations):
            ctx.trim_messages()

            response = ollama_client.chat(
                model    = model,
                messages = ctx.messages,
                tools    = tool_schemas,
            )
            msg = response.message

            logger.info(
                f"[{agent_name}] iter={iteration} "
                f"tool_calls={[tc.function.name for tc in (msg.tool_calls or [])]} "
                f"content_len={len(msg.content or '')}"
            )

            # Serialize to dict to avoid mixed-type list issues
            # NOTE: tool_call_id behavior with qwen2.5 not verified - see plan "Chưa verify"
            msg_dict = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                msg_dict["tool_calls"] = [
                    {"type": "function", "function": {
                        "name":      tc.function.name,
                        "arguments": tc.function.arguments or {},
                    }}
                    for tc in msg.tool_calls
                ]
            ctx.messages.append(msg_dict)

            if not msg.tool_calls:
                if not msg.content:
                    logger.warning(f"[{agent_name}] LLM returned empty content and no tool_calls - tools may not have been found or prompt is unclear")
                ctx.result = msg.content
                return ctx

            for tc in msg.tool_calls:
                tool = tools.get(tc.function.name)
                if not tool:
                    logger.warning(f"[{agent_name}] LLM called unknown tool '{tc.function.name}' - available: {list(tools.keys())}")
                try:
                    tool_result = (
                        tool.run(tc.function.arguments or {}, ctx)
                        if tool
                        else f"[unknown tool: {tc.function.name}]"
                    )
                    logger.info(f"[{agent_name}] tool '{tc.function.name}' result: {tool_result[:200]}")
                except Exception as e:
                    logger.warning(f"[{agent_name}] tool '{tc.function.name}' error: {e}")
                    tool_result = f"[tool error: {e}]"

                ctx.messages.append({"role": "tool", "content": str(tool_result)[:8000]})

        ctx.result = "[max_iterations reached]"
        return ctx
