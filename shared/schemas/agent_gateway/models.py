from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class AgentRunRequest(BaseModel):
    user_input:  str            = Field(..., max_length=4000)
    agent_type:  str | None     = Field(None, max_length=100)
    permission:  str            = ""
    state:       dict           = {}


class AgentTaskResponse(BaseModel):
    task_id:    str
    agent_type: str
    status:     int         # 0=PENDING 1=RUNNING 2=DONE 3=FAILED
    result:     Any | None  = None
    error:      str | None  = None
    retry:      int         = 0
