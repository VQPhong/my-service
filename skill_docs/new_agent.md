# Skill: /new-agent

Thêm agent mới vào Agent Gateway (`$ARGUMENTS` - format: `<agent_type_key> <mô tả ngắn>`).

Ví dụ: `/new-agent report_agent Tổng hợp báo cáo theo yêu cầu từ người dùng`

---

## Đọc trước

- `shared/agents/base_agent.py` - contract `run(ctx, ollama_client, model) -> AgentContext`
- `shared/agents/react_agent.py` - ReAct loop (tool calling)
- `shared/agents/registry.py` - nơi đăng ký agent
- `shared/agents/context.py` - `AgentContext` (user_input, messages, state, connections)
- `migration/qdrant/2026Apr25_002_add-ag-agents_ok.py` - cách seed collection `ag_agents`
- `app_modules/agent_gateway/README.md` - tổng quan kiến trúc gateway

---

## Chọn base class

| Trường hợp | Base class |
|---|---|
| Agent cần gọi API bên ngoài, dùng tool calling | `ReActAgent` |
| Agent quản lý hội thoại thủ công (nhiều lượt, có state riêng) | `BaseAgent` |
| Agent đơn giản: 1 lượt LLM → trả kết quả | `BaseAgent` |

---

## Bước 1 - Tạo file agent

Tạo `shared/agents/<agent_type_key>_agent.py`.

### Nếu dùng BaseAgent (1 lượt hoặc hội thoại thủ công)

```python
from __future__ import annotations

from shared.agents.base_agent import BaseAgent
from shared.agents.context import AgentContext


class <ClassName>Agent(BaseAgent):
    DESCRIPTION = "<Mô tả khi nào dùng agent này - dùng cho semantic routing>"

    def run(self, ctx: AgentContext, ollama_client, model: str) -> AgentContext:
        # ctx.connections có sẵn: "postgres", "qdrant", "falkor"
        # ctx.state: dict do client truyền vào (session_id, username, draft, …)
        # ctx.user_input: câu hỏi / yêu cầu của người dùng
        # ctx.permission: chuỗi phân quyền

        response = ollama_client.chat(
            model    = model,
            messages = [
                {"role": "system", "content": "<system prompt của bạn>"},
                {"role": "user",   "content": ctx.user_input},
            ],
        )
        ctx.result = response.message.content
        return ctx
```

### Nếu dùng ReActAgent (tool calling)

```python
from __future__ import annotations

from shared.agents.react_agent import ReActAgent
from shared.agents.context import AgentContext
from shared.agents.tools.base_tool import BaseTool


class <ClassName>Agent(ReActAgent):
    DESCRIPTION = "<Mô tả khi nào dùng agent này - dùng cho semantic routing>"

    def system_prompt(self, ctx: AgentContext) -> str:
        return (
            "Bạn là một AI assistant. "
            "Hãy sử dụng các công cụ được cung cấp để trả lời câu hỏi của người dùng bằng tiếng Việt."
        )

    def get_tools(self, ctx: AgentContext) -> dict[str, BaseTool]:
        # Trả về {tool_name: tool_instance}
        # Tool có thể nhận ctx để dùng ctx.connections, ctx.state, ...
        return {
            "<tool_name>": <MyTool>(),
        }
```

**Quy tắc `DESCRIPTION`:** viết từ góc độ người dùng - "khi nào họ nên dùng agent này". Câu mô tả này sẽ được embed vào Qdrant để semantic routing tự động chọn đúng agent.

---

## Bước 2 - Tạo Tool (chỉ khi dùng ReActAgent)

Tạo `shared/agents/tools/<tool_name>_tool.py`:

```python
from __future__ import annotations

from shared.agents.tools.base_tool import BaseTool
from shared.agents.context import AgentContext


class <MyTool>(BaseTool):
    name        = "<tool_name>"
    description = "<Mô tả ngắn cho LLM biết khi nào dùng tool này>"
    parameters  = {
        "type": "object",
        "properties": {
            "<param1>": {
                "type":        "string",
                "description": "<Mô tả param1>",
            },
            "<param2>": {
                "type":        "integer",
                "description": "<Mô tả param2>",
            },
        },
        "required": ["<param1>"],
    }

    def run(self, arguments: dict, ctx: AgentContext) -> str:
        # arguments là dict do LLM extract từ prompt (khớp với parameters schema)
        # Trả về string - LLM đọc kết quả này và quyết định bước tiếp
        param1 = arguments.get("<param1>", "")
        # ... thực hiện logic ...
        return f"Kết quả: ..."
```

---

## Bước 3 - Đăng ký vào registry

Mở `shared/agents/registry.py`, thêm import và dòng đăng ký trong `_register()`:

```python
def _register() -> None:
    from shared.agents.skill_agent import SkillAgent
    from shared.agents.survey_agent import SurveyProposalAgent
    from shared.agents.chatbot_rag_agent import ChatbotRAGAgent
    from shared.agents.<agent_type_key>_agent import <ClassName>Agent  # thêm dòng này

    AGENT_REGISTRY["skill"]              = SkillAgent
    AGENT_REGISTRY["survey_proposal"]    = SurveyProposalAgent
    AGENT_REGISTRY["chatbot_rag"]        = ChatbotRAGAgent
    AGENT_REGISTRY["<agent_type_key>"]   = <ClassName>Agent            # thêm dòng này
```

---

## Bước 4 - Tạo migration seed ag_agents

Migration 002 (`2026Apr25_002_add-ag-agents_ok.py`) đã tồn tại và seed toàn bộ `AGENT_REGISTRY`. Tạo một migration mới để re-seed sau khi thêm agent:

Tạo file `migration/qdrant/<yyyyMMMdd>_<seq>_add-<agent_type_key>-agent.py` (chưa có `_ok`):

```python
"""Migration - thêm <agent_type_key> vào collection ag_agents."""
import sys
import os

from ollama import Client as OllamaClient
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _root not in sys.path:
    sys.path.insert(0, _root)


def run(params: dict) -> None:
    client      = QdrantClient(url=params["url"], api_key=params.get("api_key"))
    ollama      = OllamaClient(host=params["ollama_url"])
    embed_model = params["embed_model"]

    # Seed lại toàn bộ AGENT_REGISTRY (idempotent - upsert theo idx)
    from shared.agents.registry import AGENT_REGISTRY

    points = []
    for idx, (agent_type, agent_cls) in enumerate(AGENT_REGISTRY.items()):
        description = getattr(agent_cls, "DESCRIPTION", "") or agent_type
        print(f"  Embedding '{agent_type}': {description[:60]}")
        resp   = ollama.embed(model=embed_model, input=description)
        vector = resp.embeddings[0]
        points.append(PointStruct(
            id      = idx,
            vector  = vector,
            payload = {"agent_type": agent_type, "description": description},
        ))

    client.upsert(collection_name="ag_agents", points=points)
    print(f"  Upserted {len(points)} agent(s) vào 'ag_agents'.")
    print("Migration hoàn thành.")
```

**Chạy migration:**

```bash
python migration/qdrant.py migration/qdrant/<tên_file>.py
```

Sau khi chạy thành công, đổi tên file thêm `_ok`:

```bash
# Ví dụ:
mv migration/qdrant/2026Apr27_004_add-report-agent.py \
   migration/qdrant/2026Apr27_004_add-report-agent_ok.py
```

> **Tại sao upsert toàn bộ thay vì chỉ agent mới?** Point ID trong `ag_agents` là `idx` (0-based từ `enumerate`). Thêm agent mới vào cuối `_register()` sẽ có idx tiếp theo chưa tồn tại → upsert an toàn. Các agent cũ được upsert lại với cùng vector (idempotent).

---

## Bước 5 - Cập nhật README

Mở `app_modules/agent_gateway/README.md`, thêm dòng vào bảng **Các agent hiện có**:

```markdown
| `<agent_type_key>` | `<ClassName>Agent` | <Mô tả> | Hoàn chỉnh |
```

---

## Kiểm tra

1. Khởi động gateway và gọi với `agent_type` rõ ràng:

```bash
curl -X POST http://localhost:8005/agents/run/sync \
  -H "Content-Type: application/json" \
  -d '{"user_input": "<câu test>", "agent_type": "<agent_type_key>"}'
```

2. Kiểm tra semantic routing (bỏ trống `agent_type`):

```bash
curl -X POST http://localhost:8005/agents/run/sync \
  -H "Content-Type: application/json" \
  -d '{"user_input": "<câu hỏi mô tả đúng use-case của agent>"}'
```

Response phải có `"agent_type": "<agent_type_key>"`.

3. Kiểm tra log worker xem agent được khởi tạo đúng class.
