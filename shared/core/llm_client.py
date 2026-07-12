"""Centralized LLM chat client - swap provider here, nowhere else.

Usage:
    from shared.core.llm_client import LLMClient, create_llm_client

Normalized response types mirror the Ollama SDK structure so callers need
no changes when switching providers - only this file changes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ollama import Client as OllamaClient

from shared.core.setting_common import QDRANT_OLLAMA_URL


@dataclass
class ToolFunction:
    name: str
    arguments: dict


@dataclass
class ToolCall:
    function: ToolFunction


@dataclass
class ChatMessage:
    content: str | None
    tool_calls: list[ToolCall] | None = field(default=None)


@dataclass
class ChatResponse:
    message: ChatMessage


class LLMClient:
    """Thin adapter over Ollama. Swap provider by replacing the implementation here."""

    def __init__(self, host: str = QDRANT_OLLAMA_URL):
        self._client = OllamaClient(host=host)

    def chat(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        format: str | None = None,
        options: dict | None = None,
    ) -> ChatResponse:
        kwargs: dict[str, Any] = {"model": model, "messages": messages}
        if tools is not None:
            kwargs["tools"] = tools
        if format is not None:
            kwargs["format"] = format
        if options is not None:
            kwargs["options"] = options

        raw = self._client.chat(**kwargs)
        msg = raw.message

        tool_calls: list[ToolCall] | None = None
        if msg.tool_calls:
            tool_calls = [
                ToolCall(function=ToolFunction(
                    name=tc.function.name,
                    arguments=tc.function.arguments or {},
                ))
                for tc in msg.tool_calls
            ]

        return ChatResponse(message=ChatMessage(
            content=msg.content,
            tool_calls=tool_calls,
        ))


def create_llm_client(host: str = QDRANT_OLLAMA_URL) -> LLMClient:
    return LLMClient(host=host)
