# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Giao thức làm việc (BẮT BUỘC TUÂN THỦ)

**Tên user:** Luôn luôn gọi user là **P. Helldiver** trong mọi phản hồi, không có ngoại lệ.
Nếu agent ngừng gọi user theo tên này → đây là dấu hiệu hallucination, user sẽ dừng session.

**Mục tiêu hiện tại (Refactor Session):**
Codebase này đang được refactor theo hướng dẫn của Mr.Helldiver với vai trò senior developer + senior architect.
Mục tiêu:
1. Đánh giá toàn bộ cấu trúc thực tế và phát hiện các vi phạm so với kiến trúc phân tầng đã định nghĩa.
2. Lập kế hoạch refactor cụ thể, ưu tiên theo mức độ ảnh hưởng.
3. Thực thi từng bước có sự xác nhận của Mr.Helldiver trước khi tiến hành thay đổi lớn.


## Chạy module

Mỗi module là một FastAPI service độc lập, chạy riêng port:

```bash
uvicorn app_modules.qdrant_ingestor.main:app   --port 8000 --reload
uvicorn app_modules.survey_proposal.main:app   --port 8002 --reload
uvicorn app_modules.internal_chatbot.main:app  --port 8003 --reload
uvicorn app_modules.ppe_camera.main:app        --port 8001 --reload
```

Test:
```bash
pytest tests/unit_tests/ -v                # unit tests (CI/CD)
python tests/manual_tests/<file>.py        # manual end-to-end
```

Python: **3.10.11**

## Kiến trúc phân tầng (BẮT BUỘC TUÂN THỦ)

```
shared/db/              → connection management ONLY (pool, retry, ping)
shared/repository/      → base query helpers (fetch_one, fetch_all, execute, upsert)
shared/services/        → business logic, dùng repository handlers
shared/routers/         → FastAPI endpoints, không chứa logic
shared/schemas/         → Pydantic models (DTO)
app_modules/{module}/   → entry point (main.py, setting.py)
```

**Quy tắc:**
- `shared/db/` không chứa query. `shared/repository/` không chứa business logic.
- `shared/services/` không import trực tiếp từ `shared/db/` - chỉ qua `repository`.
- `app_modules/` chỉ chứa lifecycle, router binding, config - không chứa business logic.
- Trước khi thêm file mới vào `shared/`, đọc **[README.md → Cấu trúc mã nguồn](README.md#cấu-trúc-mã-nguồn)**.

**Shared settings:**
- `shared/core/setting.py` - Postgres, FalkorDB, camera, PPE config
- `shared/core/setting_common.py` - Qdrant + Ollama (dùng chung nhiều module)
- `app_modules/{module}/setting.py` - config riêng của module, re-export từ core nếu cần

## Quy ước đặt tên tài nguyên

Format: `{module_prefix}_{resource_name}`

| Module | Prefix | Ví dụ |
|---|---|---|
| qdrant_ingestor | `qi_` | `qi_docs`, `qi_skills`, `qi_ingest_tasks`, `qi_graph` |
| software_proposal / survey | `sp_` | `sp_software_proposal`, `sp_survey_sessions` |
| zone_monitor_camera | `zm_` | `zm_zone_events` |
| agent_gateway (upcoming) | `ag_` | `ag_agent_tasks` |

## Skills - Tài liệu kỹ thuật

Trước khi tạo module camera mới, thêm API endpoint, hoặc thêm detector - đọc tài liệu skill tại
**[`skill_docs/index.md`](skill_docs/index.md)** để chọn đúng skill template.

| Tình huống | Tài liệu |
|---|---|
| Thêm API endpoint mới (schema + router + đăng ký) | `skill_docs/new_route/route.md` |
| Đóng gói module lên Docker | `skill_docs/new_module/docker.md` |
| Chuẩn hóa README cho module | `skill_docs/new_module/readme.md` |
| Tạo module camera giám sát mới từ đầu | `skill_docs/new_camera_module.draft.md` |
| Thêm loại AI detector mới vào pipeline | `skill_docs/new_module/detector.md` |
| Thêm agent mới vào Agent Gateway | `skill_docs/new_agent.md` *(upcoming)* |
| Gọi LLM hoặc embedding (Ollama → provider khác) | `skill_docs/ollama_integration.md` |

Skills được deploy vào `.claude/commands/` để dùng slash command - xem hướng dẫn deploy tại `skill_docs/index.md`.

## Qdrant Migrations

Tất cả thao tác tạo collection và seed dữ liệu ban đầu cho Qdrant được quản lý qua migration system:

```
migration/
  qdrant.py          ← runner: chọn và chạy migration file
  qdrant/            ← migration files
    <yyyyMMMdd>_<seq>_<summary>.py       ← chưa chạy
    <yyyyMMMdd>_<seq>_<summary>_ok.py   ← đã chạy (thêm _ok sau khi chạy thành công)
```

**Chạy migration:**
```bash
python migration/qdrant.py            # chọn file từ danh sách
python migration/qdrant.py migration/qdrant/<file>.py   # chạy trực tiếp
```

**Quy tắc:**
- Startup code của các module **KHÔNG ĐƯỢC** tự tạo collection hay seed data - phải dùng migration.
- Nếu `ensure_*_collection()` hay `seed_*()` cần chạy khi startup → chuyển thành migration file.
- File đã chạy có suffix `_ok` - nếu chạy lại, runner sẽ hỏi xác nhận.

## Agent Gateway

FastAPI service (`app_modules/agent_gateway/`, port 8005) - entry point cho tất cả AI agents.

```bash
uvicorn app_modules.agent_gateway.main:app --port 8005 --reload
```

**Kiến trúc agent:**
```
shared/agents/
  base_agent.py       ← abstract contract: run()
  react_agent.py      ← ReAct loop (LLM → tool_calls → dispatch → repeat)
  skill_agent.py      ← SkillAgent(ReActAgent): dynamic tool discovery từ qi_skills
  survey_agent.py     ← SurveyProposalAgent(BaseAgent): turn-based survey flow
  registry.py         ← AGENT_REGISTRY = {"skill": SkillAgent, "survey_proposal": ...}
  tools/
    base_tool.py      ← abstract: to_schema(), run()
    skill_tool.py     ← wraps SkillResult, gọi api_url qua httpx
```

**API:**
```
POST /agents/run          body: {user_input, agent_type?: str, state?, permission?}
GET  /agents/tasks/{id}   → {status, result}
```

`agent_type` là optional - nếu không có hoặc không tồn tại trong registry → semantic search `ag_agents` (Qdrant) → fallback `"skill"`.

**Thêm agent mới:** kế thừa `BaseAgent`/`ReActAgent`, khai báo `DESCRIPTION`, thêm vào `AGENT_REGISTRY`, chạy migration `002` để seed `ag_agents`.

**Tool calling:** `qwen2.5:7b-instruct` - xem `poc/test_agent.py` để hiểu format. `AgentContext.connections` inject `{"postgres", "qdrant", "falkor"}`.

## Quy tắc viết README (BẮT BUỘC TUÂN THỦ)

Khi viết hoặc cập nhật bảng **Cấu hình hệ thống** trong bất kỳ file README nào:
- **Không ghi giá trị mặc định** cho các biến liên quan tới phạm trù: username, password, và base URL (host/IP/domain).
- **Được phép** ghi path endpoint (ví dụ `/api/ingest/callback`), port, tên collection/database, model name - vì các giá trị này không nhạy cảm.
- Dùng placeholder mô tả thay cho giá trị thật, ví dụ: `<host>`, `<password>`, `<username>`.
- Rule này **chỉ áp dụng cho README.md** - code và setting files (ví dụ `setting.py`) được phép có giá trị mặc định trong `os.getenv(...)`.

## Quy tắc viết Test (BẮT BUỘC TUÂN THỦ)

**Phân loại và vị trí file test:**

- **Manual test (test gọi API, test thủ công):**
  - **BẮT BUỘC** tạo file trong thư mục: `tests/manual_tests/`
  - Chỉ dùng cho mục đích kiểm tra nhanh, debug, hoặc validate flow end-to-end qua API
  - **KHÔNG** được coi là test chính thức trong pipeline CI/CD
  - Luôn luôn cho file thuộc folder `tests/manual_tests/` vào trong .gitignore

- **Unit test:**
  - **BẮT BUỘC** viết trong thư mục: `tests/unit_tests/`
  - Mỗi test phải độc lập, không phụ thuộc external service (DB, API thật, v.v.)
  - **BẮT BUỘC** sử dụng mock/stub khi có dependency bên ngoài
  - Phải có khả năng chạy tự động trong CI/CD

**Ràng buộc nghiêm ngặt:**

- **KHÔNG ĐƯỢC** tạo file test ngoài hai thư mục:
  - `tests/manual_tests/`
  - `tests/unit_tests/`
- **KHÔNG ĐƯỢC** trộn lẫn manual test và unit test trong cùng một file
- Nếu không xác định rõ loại test, **bắt buộc phải xác nhận lại với user**
