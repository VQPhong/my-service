| Thao tác                                      |
|-----------------------------------------------|
| [<= Quay về file README gốc](../../README.md) |

# Module: agent_gateway

**Entry point:** `app_modules/agent_gateway/main.py`

## Mô tả

Module `agent_gateway` là cổng vào chung cho toàn bộ AI agent trong hệ thống. Client gửi yêu cầu, gateway xếp vào hàng đợi (PostgreSQL), worker pool lấy ra và chạy agent phù hợp, kết quả được lưu lại để client poll hoặc nhận ngay qua endpoint đồng bộ.

Ba loại agent hiện có: **SkillAgent** (gọi API qua tool calling), **SurveyProposalAgent** (hỏi đáp thu thập yêu cầu phần mềm), **ChatbotRAGAgent** (RAG chatbot - chưa implement đầy đủ). Nếu client không chỉ định loại agent, hệ thống tự routing bằng semantic search trên Qdrant.

---

## Mục lục

1. [Cài đặt & Chạy](#cài-đặt--chạy)
2. [Nguyên lý hoạt động](#nguyên-lý-hoạt-động)
   - 2.1 [Kiến trúc tổng quan](#kiến-trúc-tổng-quan)
   - 2.2 [Các agent hiện có](#các-agent-hiện-có)
   - 2.3 [ReAct Loop](#react-loop)
   - 2.4 [Semantic Routing](#semantic-routing)
3. [Cấu hình hệ thống](#cấu-hình-hệ-thống)
4. [API Endpoints](#api-endpoints)
5. [Hướng dẫn dev sử dụng](#hướng-dẫn-dev-sử-dụng)
   - 5.1 [Async vs Sync](#async-vs-sync)
   - 5.2 [Truyền state và permission](#truyền-state-và-permission)
   - 5.3 [Thêm skill mới cho SkillAgent](#thêm-skill-mới-cho-skillagent)
   - 5.4 [Thêm agent mới vào registry](#thêm-agent-mới-vào-registry)
6. [Dependencies chính](#dependencies-chính)

---

## Cài đặt & Chạy

```bash
pip install -r requirements.txt
```

> Yêu cầu: PostgreSQL đang chạy và bảng `ag_agent_tasks` đã được tạo. Qdrant và FalkorDB là tuỳ chọn - gateway chạy bình thường nếu thiếu, chỉ mất chức năng semantic routing và graph patterns.

**Chạy local:**

```bash
uvicorn app_modules.agent_gateway.main:app --reload --port 8005
```

Swagger UI:

```
http://127.0.0.1:8005/docs
```

---

## Nguyên lý hoạt động

### Kiến trúc tổng quan

Gateway hoạt động theo mô hình **async task queue** - client không chờ kết quả ngay mà poll về sau:

```
Client
  │
  │  POST /agents/run
  ▼
┌─────────────────────────────────────┐
│         Agent Gateway               │
│                                     │
│  1. Resolve agent_type              │
│     (registry → semantic routing)   │
│                                     │
│  2. INSERT ag_agent_tasks           │
│     status = PENDING                │
│                                     │
│  3. Trả về task_id (202)            │
└──────────────┬──────────────────────┘
               │
               │  (background poll mỗi 3s)
               ▼
┌─────────────────────────────────────┐
│     Worker Pool (N workers)         │
│                                     │
│  claim_task() - SELECT FOR UPDATE   │
│  SKIP LOCKED (không race condition) │
│                                     │
│  agent.run(ctx)                     │
│    → on_success: status = DONE      │
│    → on_failure: retry / FAILED     │
└─────────────────────────────────────┘
               │
               ▼
Client: GET /agents/tasks/{task_id}  ← poll đến khi status = 2 (DONE)
```

**Kết nối khi startup:**

| Kết nối | Bắt buộc | Ghi chú |
|---------|---------|---------|
| PostgreSQL | Có | Crash nếu không kết nối được |
| Qdrant | Không | Log warning, semantic routing tắt |
| FalkorDB | Không | Log warning, graph patterns tắt |
| Ollama | Có (ngầm) | `AGENT_LLM_MODEL` phải tồn tại trên server |

---

### Các agent hiện có

| Key | Class | Mô tả | Trạng thái |
|-----|-------|-------|-----------|
| `skill` | `SkillAgent` | Tìm skill phù hợp trong `qi_skills`, gọi API qua tool calling | Hoàn chỉnh |
| `survey_proposal` | `SurveyProposalAgent` | Hỏi đáp nhiều lượt để thu thập yêu cầu phần mềm | Hoàn chỉnh |
| `chatbot_rag` | `ChatbotRAGAgent` | RAG chatbot trả lời từ tài liệu nội bộ | Chưa implement |

Định nghĩa registry tại `shared/agents/registry.py`.

---

### ReAct Loop

`SkillAgent` sử dụng vòng lặp ReAct (Reason + Act):

```
┌──────────────────────────────────────────────────────┐
│  ReAct Loop (tối đa 10 vòng)                         │
│                                                      │
│  ┌─────────┐    tool_calls?    ┌──────────────────┐  │
│  │   LLM   │ ─── có ────────→ │  Dispatch tools  │  │
│  │(Ollama) │                  │  (SkillTool.run)  │  │
│  │         │ ← kết quả ────── │  HTTP → API URL  │  │
│  └─────────┘                  └──────────────────┘  │
│       │                                              │
│    không có tool_calls                               │
│       ▼                                              │
│   Trả về ctx.result                                  │
└──────────────────────────────────────────────────────┘
```

Mỗi `SkillTool` wrap một `SkillResult` từ Qdrant - tên, mô tả, `payloadSchema` và `api_url`. Agent tự extract tham số từ prompt rồi gọi HTTP (GET/POST/PUT/PATCH/DELETE).

`SurveyProposalAgent` **không dùng ReAct** - một lượt LLM duy nhất quản lý toàn bộ hội thoại qua `survey_service`.

---

### Semantic Routing

Khi `agent_type` bị bỏ trống hoặc không tồn tại trong registry:

```
user_input
    │
    ▼  embed (Ollama)
    │
    ▼  search Qdrant collection ag_agents
    │  (mỗi agent có 1 point với vector = embed(DESCRIPTION))
    │
    ├── score >= threshold (0.5) → dùng agent_type khớp nhất
    └── không khớp / Qdrant offline → fallback "skill"
```

Để routing hoạt động đúng, cần chạy migration `002` để seed collection `ag_agents` sau khi thêm agent mới.

---

## Cấu hình hệ thống

Khai báo tại `app_modules/agent_gateway/setting.py`, đọc từ môi trường.

### Agent Gateway

| Biến | Mặc định | Mô tả |
|------|----------|-------|
| `AGENT_LLM_MODEL` | `qwen2.5:7b-instruct` | Model Ollama dùng cho tất cả agent |
| `AGENT_WORKER_POLL_INTERVAL` | `3` | Giây nghỉ giữa 2 lần poll khi queue rỗng |
| `AGENT_WORKERS` | `2` | Số worker chạy song song |

### PostgreSQL (bắt buộc)

| Biến | Mặc định | Mô tả |
|------|----------|-------|
| `POSTGRES_HOST` | `<host>` | Host PostgreSQL |
| `POSTGRES_PORT` | `8003` | Port |
| `POSTGRES_USER` | `<username>` | Username |
| `POSTGRES_PASSWORD` | `<password>` | Password |
| `POSTGRES_DB` | `rrc_machine_learning` | Database |

### Qdrant & Ollama (tuỳ chọn)

| Biến | Mặc định | Mô tả |
|------|----------|-------|
| `QDRANT_URL` | `http://<host>:<port>` | Qdrant REST endpoint |
| `QDRANT_API_KEY` | `<password>` | API key |
| `QDRANT_SKILLS_COLLECTION` | `qi_skills` | Collection skill registry |
| `QDRANT_VECTOR_SIZE` | `2560` | Số chiều vector |
| `QDRANT_EMBED_MODEL` | `qwen3-embedding:4b` | Model embedding trên Ollama |
| `QDRANT_OLLAMA_URL` | `http://<host>:<port>` | Ollama server |

### FalkorDB (tuỳ chọn)

| Biến | Mặc định | Mô tả |
|------|----------|-------|
| `FALKOR_HOST` | `<host>` | Host FalkorDB |
| `FALKOR_PORT` | `8004` | Port |
| `FALKOR_PASSWORD` | `<password>` | Password |
| `FALKOR_GRAPH_NAME` | `qi_graph` | Tên đồ thị |

---

## API Endpoints

| Method | Path | Mô tả | Status |
|--------|------|-------|--------|
| `POST` | `/agents/run` | Tạo task, trả về ngay | 202 |
| `POST` | `/agents/run/sync` | Tạo task, block đến khi done (timeout 30s) | 200 |
| `GET` | `/agents/tasks/{task_id}` | Poll kết quả task | 200 |

**Request body (dùng cho cả `/run` và `/run/sync`):**

```json
{
  "user_input": "Cho tôi biết tồn kho linh kiện ABC-1234",
  "agent_type": "skill",
  "permission": "internal",
  "state": {}
}
```

| Field | Bắt buộc | Mô tả |
|-------|---------|-------|
| `user_input` | Có | Câu hỏi / yêu cầu, tối đa 4000 ký tự |
| `agent_type` | Không | `skill`, `survey_proposal`, `chatbot_rag` - bỏ trống để auto routing |
| `permission` | Không | Chuỗi phân quyền, mặc định `""` |
| `state` | Không | Dict trạng thái phiên, xem [Truyền state và permission](#truyền-state-và-permission) |

**POST `/agents/run` - Response (202):**

```json
{
  "task_id": "550e8400-e29b-41d4-a716-446655440000",
  "resolved_agent_type": "skill"
}
```

**GET `/agents/tasks/{task_id}` - Response (200):**

```json
{
  "task_id": "550e8400-e29b-41d4-a716-446655440000",
  "agent_type": "skill",
  "status": 2,
  "result": { "response": "Tồn kho ABC-1234: 42 đơn vị" },
  "error": null,
  "retry": 0,
  "created_at": "2026-04-27T09:00:00+00:00",
  "updated_at": "2026-04-27T09:00:03+00:00"
}
```

| `status` | Ý nghĩa |
|---------|---------|
| `0` | PENDING - chờ worker |
| `1` | RUNNING - đang xử lý |
| `2` | DONE - hoàn thành |
| `3` | FAILED - lỗi (xem `error`) |

**Retry khi thất bại:** tối đa 5 lần, backoff exponential (`30 × 2^retry` giây). Task lỗi vĩnh viễn (`permanent = true`) không retry.

---

## Hướng dẫn dev sử dụng

### Async vs Sync

**Dùng `/run` (async) khi:**
- Client có UI (chatbot, dashboard) và có thể poll
- Task dự kiến chạy lâu (nhiều tool calls)

```python
# 1. Gửi task
resp = httpx.post("http://localhost:8005/agents/run", json={
    "user_input": "Tồn kho ABC-1234?",
    "agent_type": "skill",
    "permission": "internal",
})
task_id = resp.json()["task_id"]

# 2. Poll đến khi done
while True:
    r = httpx.get(f"http://localhost:8005/agents/tasks/{task_id}")
    data = r.json()
    if data["status"] in (2, 3):  # DONE hoặc FAILED
        break
    time.sleep(1)

print(data["result"])
```

**Dùng `/run/sync` khi:**
- Script kiểm thử, CLI tool, hoặc service nội bộ cần kết quả ngay
- Thời gian xử lý dự kiến dưới 30 giây

```python
resp = httpx.post("http://localhost:8005/agents/run/sync", json={
    "user_input": "Hỏi tôi câu hỏi đầu tiên để lấy yêu cầu phần mềm",
    "agent_type": "survey_proposal",
    "state": {"username": "user123", "session_id": "sess_abc", "draft": {}},
}, timeout=35)
print(resp.json()["result"])
```

> `/run/sync` trả 504 nếu quá 30s, 502 nếu agent FAILED.

---

### Truyền state và permission

`state` là dict tự do, mỗi agent đọc các key riêng của mình:

**SkillAgent** - không cần state đặc biệt. `permission` dùng để lọc skill:

```json
{
  "user_input": "...",
  "agent_type": "skill",
  "permission": "sales_read"
}
```

**SurveyProposalAgent** - cần các key sau trong `state`:

```json
{
  "user_input": "...",
  "agent_type": "survey_proposal",
  "state": {
    "username": "nguyen.van.a",
    "session_id": "sess_20260427_001",
    "draft": {}
  }
}
```

| Key | Mô tả |
|-----|-------|
| `username` | Tên người dùng, dùng để load lịch sử hội thoại |
| `session_id` | ID phiên, dùng để nhóm các lượt hội thoại |
| `draft` | Dict yêu cầu đang được thu thập - truyền nguyên xi từ response trước |

**ChatbotRAGAgent** (chưa implement đầy đủ):

```json
{
  "state": {
    "permissions": ["internal", "hr"],
    "session_id": "sess_abc"
  }
}
```

---

### Thêm skill mới cho SkillAgent

Không cần sửa code. Upsert skill vào Qdrant collection `qi_skills` qua API của `qdrant_ingestor`:

```bash
curl -X POST http://localhost:8010/skills \
  -H "Content-Type: application/json" \
  -d '{
    "name": "lookup_inventory",
    "description": "Tra cứu tồn kho linh kiện theo mã part. Dùng khi người dùng hỏi về số lượng tồn kho.",
    "permission": "internal",
    "apiUrl": "http://erp-host/api/inventory",
    "httpMethod": "GET",
    "payloadSchema": {
      "type": "object",
      "properties": {
        "partNo": { "type": "string", "description": "Mã part number" }
      },
      "required": ["partNo"]
    },
    "responseDescription": "Số lượng tồn kho hiện tại",
    "examplePrompts": ["Còn bao nhiêu linh kiện ABC-1234?"],
    "isActive": true
  }'
```

Sau khi upsert, `SkillAgent` sẽ tự tìm skill này qua semantic search trong lần chạy tiếp theo - không cần restart service.

> Xem chi tiết schema tại `shared/schemas/agent_skill/models.py`.

---

### Thêm agent mới vào registry

**Bước 1 - Tạo class agent:**

```python
# shared/agents/my_agent.py
from shared.agents.base_agent import BaseAgent
from shared.agents.context import AgentContext

class MyAgent(BaseAgent):
    DESCRIPTION = "Mô tả ngắn khi nào dùng agent này - dùng cho semantic routing"

    def run(self, ctx: AgentContext, ollama_client, model: str) -> AgentContext:
        # Implement logic ở đây
        ctx.result = {"response": "..."}
        return ctx
```

Hoặc kế thừa `ReActAgent` nếu cần vòng lặp tool calling:

```python
from shared.agents.react_agent import ReActAgent

class MyAgent(ReActAgent):
    DESCRIPTION = "..."

    def system_prompt(self, ctx: AgentContext) -> str:
        return "System prompt của bạn..."

    def get_tools(self, ctx: AgentContext) -> dict:
        return {"tool_name": MyTool()}
```

**Bước 2 - Đăng ký vào registry:**

```python
# shared/agents/registry.py
from shared.agents.my_agent import MyAgent

AGENT_REGISTRY: dict[str, type[BaseAgent]] = {
    "skill": SkillAgent,
    "survey_proposal": SurveyProposalAgent,
    "chatbot_rag": ChatbotRAGAgent,
    "my_agent": MyAgent,        # thêm vào đây
}
```

**Bước 3 - Seed Qdrant để semantic routing nhận biết agent mới:**

```bash
python migration/qdrant.py migration/qdrant/002_<file>_ok.py
```

> Nếu migration `002` chưa có hoặc cần tạo mới - tạo file migration upsert thêm 1 point vào collection `ag_agents` với payload `{agent_type: "my_agent", description: MyAgent.DESCRIPTION}`.

---

## Dependencies chính

| Thư viện | Mục đích |
|---------|---------|
| `fastapi` | REST API server |
| `psycopg2-binary` | PostgreSQL - task queue state machine |
| `qdrant-client` | Semantic routing, skill discovery |
| `falkordb` | Graph patterns cho SurveyProposalAgent |
| `httpx` | HTTP calls từ SkillTool tới API endpoints bên ngoài |
| `ollama` | LLM inference (tool calling + embedding) |
