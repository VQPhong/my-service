from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentContext:
    user_input:   str
    messages:     list[dict] = field(default_factory=list)
    state:        dict       = field(default_factory=dict)
    permission:   str        = ""
    result:       str | None = None
    max_messages: int        = 40

    # Keys chuẩn: "postgres", "qdrant", "falkor"
    connections:  dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_input(cls, payload: dict) -> "AgentContext":
        return cls(
            user_input  = payload.get("user_input", ""),
            state       = payload.get("state", {}),
            permission  = payload.get("permission", ""),
        )

    def trim_messages(self) -> None:
        """Giữ system message (index 0) + max_messages turns gần nhất."""
        if self.max_messages <= 0:
            raise ValueError(f"max_messages phải > 0, got {self.max_messages}")
        if len(self.messages) <= self.max_messages + 1:
            return
        system = self.messages[:1]
        recent = self.messages[-(self.max_messages):]
        self.messages = system + recent
