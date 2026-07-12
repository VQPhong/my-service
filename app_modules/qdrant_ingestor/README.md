| Thao tác                                      |
|-----------------------------------------------|
| [<= Quay về file README gốc](../../README.md) |

# Module: qdrant_ingestor

**Entry point:** `app_modules/qdrant_ingestor/main.py`

## Mô tả

Module `qdrant_ingestor` là dịch vụ chịu trách nhiệm nhận tài liệu Markdown từ hệ thống ABP, xử lý, phân mảnh (chunk), vector hóa và lưu trữ vào Qdrant để phục vụ tìm kiếm ngữ nghĩa. Module hoạt động hoàn toàn độc lập với ABP monolith theo mô hình microservice - không import model ABP, không truy vấn bảng domain của ABP. ABP chỉ cần gửi nội dung tài liệu; ingestor tự quản lý toàn bộ versioning, dedup và trạng thái pipeline.

---

## Mục lục

1. [Cài đặt & Chạy](#cài-đặt--chạy)
2. [Nguyên lý hoạt động](#nguyên-lý-hoạt-động)
   - 2.1 [Kiến trúc tổng quan](#kiến-trúc-tổng-quan)
   - 2.2 [Pipeline Ingest](#pipeline-ingest)
   - 2.3 [Chunking động theo Heading](#chunking-động-theo-heading)
   - 2.4 [Versioning & Idempotency](#versioning--idempotency)
   - 2.5 [Background Workers](#background-workers)
3. [Cấu hình hệ thống](#cấu-hình-hệ-thống)
4. [API Endpoints](#api-endpoints)
5. [Triển khai Docker](#triển-khai-docker)
6. [Cơ sở dữ liệu](#cơ-sở-dữ-liệu)
7. [Dependencies chính](#dependencies-chính)
8. [Hướng phát triển](#hướng-phát-triển)

---

## Cài đặt & Chạy

```bash
pip install -r app_modules/qdrant_ingestor/requirements.txt
```

> Yêu cầu: Qdrant, PostgreSQL và FalkorDB đang chạy và có thể kết nối được. Bảng `qi_ingest_tasks` đã được tạo trong PostgreSQL (xem [Cơ sở dữ liệu](#cơ-sở-dữ-liệu)).

**Chạy local:**

```bash
uvicorn app_modules.qdrant_ingestor.main:app --reload --port 8010
```

Swagger UI:

```
http://127.0.0.1:8010/docs
```

---

## Nguyên lý hoạt động

### Kiến trúc tổng quan

Module đóng vai trò **Ingestor Microservice** trong hệ thống, tách biệt hoàn toàn với ABP monolith:

```
┌─────────────────────────────┐         ┌──────────────────────────────┐
│       ABP Monolith          │         │     Qdrant Ingestor           │
│                             │         │                               │
│  Gửi: fileName,             │         │  IngestTasks  (PostgreSQL)    │
│        fileContent,         │──DTO──→ │  Qdrant  (vector DB)          │
│        permission           │         │  FalkorDB (graph DB)          │
│                             │ ←────── callback (HTTP)                 │
│                             │         │                               │
└─────────────────────────────┘         └──────────────────────────────┘
```

ABP chịu trách nhiệm:
- Resolve permission trước khi gửi
- Cung cấp `callbackUrl` nếu cần nhận thông báo kết quả

Ingestor chịu trách nhiệm:
- Tự sinh `taskId`, `sourceId` (= `fileName`), `versionNum`, `contentHash`
- Phát hiện nội dung không thay đổi qua `content_hash` - bỏ qua re-embed
- Chunking, embedding, lưu vector vào Qdrant
- Ghi trạng thái pipeline vào PostgreSQL
- Gọi callback về ABP khi pipeline hoàn tất

---

### Pipeline Ingest

```
POST /ingest  (nhận { fileName, fileContent, permission } từ ABP)
      │
      ▼ Ingestor tự sinh: taskId, sourceId, versionNum, contentHash
┌─────────────────────────┐
│  Tạo IngestTask         │  INSERT vào PostgreSQL, trả về 202 Accepted
│  (idempotent)           │  ON CONFLICT (source_id, version_num) DO NOTHING
└─────────────────────────┘
      │
      ▼  (background worker poll mỗi 3s)
┌─────────────────────────┐
│  Claim task             │  SELECT FOR UPDATE SKIP LOCKED
│  (atomic, no race)      │  qdrant_status: PENDING -> PROCESSING
└─────────────────────────┘
      │
      ▼
┌─────────────────────────┐
│  Archive points cũ      │  set_payload filter: {source_id, status=active}
│                         │  status -> "archived" (no-op nếu không có points)
└─────────────────────────┘
      │
      ▼
┌─────────────────────────┐
│  Chunk Markdown          │  Bước 1: MarkdownHeaderTextSplitter (heading động)
│                         │  Bước 2: RecursiveCharacterTextSplitter (700 ký tự)
└─────────────────────────┘
      │
      ▼
┌─────────────────────────┐
│  Embed + Upsert         │  OllamaEmbeddings -> PointStruct (UUID v5)
│  vào Qdrant             │  Payload: source_id, permission, h1-h6, page_content
└─────────────────────────┘
      │
      ▼
┌─────────────────────────┐
│  Cập nhật trạng thái    │  qdrant_status: PROCESSING -> DONE / FAILED
│  PostgreSQL             │  Ghi chunk_count, error_msg
└─────────────────────────┘
      │
      ▼
┌─────────────────────────┐
│  HTTP Callback -> ABP    │  { sourceName, status, taskId, abpEntityId? }
└─────────────────────────┘
```

Nếu `target = QDRANT_FALKOR`, sau khi Qdrant DONE, Falkor worker tiếp tục ghi quan hệ đồ thị vào FalkorDB.

---

### Chunking động theo Heading

Thay vì cắt cứng theo số ký tự, ingestor phân tích cấu trúc tài liệu Markdown trước khi chunk:

**Bước 1 - Phát hiện heading động:**
- Đếm số ký tự `#` liên tiếp trên mỗi dòng của tài liệu
- Chỉ dùng các cấp heading thực sự có mặt trong file (không giả định H1-H6)
- Ví dụ: tài liệu chỉ dùng `##` và `###` -> splitter chỉ tách tại 2 cấp đó

```
# Chương 1 (H1)          <- split point
## Mục 1.1 (H2)          <- split point
Nội dung mục 1.1...
## Mục 1.2 (H2)          <- split point
Nội dung mục 1.2...
```

**Bước 2 - Sub-chunk nếu section dài:**
- Section > 700 ký tự được cắt thêm bởi `RecursiveCharacterTextSplitter`
- Chunk con kế thừa đầy đủ metadata heading (`h1`, `h2`, `h3`...) từ bước 1
- Tách ưu tiên theo thứ tự: `\n\n` -> `\n` -> `. ` -> `! ` -> `? `

Kết quả: mỗi chunk mang ngữ cảnh heading đầy đủ dù nằm ở bất kỳ độ sâu nào trong tài liệu.

---

### Versioning & Idempotency

**Point ID deterministic (UUID v5):**

```
point_id = uuid5(NAMESPACE_DNS, "{source_id}:{version_num}:{chunk_index}")
```

Cùng nội dung -> cùng ID -> upsert không tạo bản sao.

**Archive points cũ (filter-based):**
Trước khi upsert version mới, worker dùng filter `{source_id=X, status="active"}` để set `status="archived"` cho toàn bộ points cũ. Không cần reconstruct explicit point IDs - no-op nếu version trước bị SKIP và không có Qdrant points.

**Phát hiện nội dung không đổi (server-side):**
Ingestor tính `content_hash` (MD5) từ `fileContent`. Worker kiểm tra xem đã có task DONE với cùng `(source_id, content_hash)` chưa - nếu có -> SKIP re-embed, tái sử dụng `chunk_count` cũ. ABP không cần biết logic này, cứ gửi request bình thường.

**Idempotency ở tầng ingestor:**
`ON CONFLICT (source_id, version_num) DO NOTHING` - 2 request đồng thời cùng file + version chỉ tạo một task duy nhất.

---

### Background Workers

3 worker chạy ngầm, mỗi worker là một `asyncio.Task` poll database:

| Worker | Việc làm | Kích hoạt |
|--------|----------|-----------|
| `qdrant-worker` | Claim -> check hash SKIP -> chunk -> embed -> upsert -> update status | `qdrant_status = PENDING` |
| `falkor-worker` | Claim -> ghi đồ thị FalkorDB -> update status *(disabled)* | `falkor_status = PENDING` AND `qdrant_status = DONE` |
| `callback-worker` | Gửi HTTP callback về ABP | Pipeline terminal (DONE/FAILED) và chưa callback |

Cơ chế `SELECT FOR UPDATE SKIP LOCKED`: nhiều instance ingestor có thể chạy song song - mỗi instance claim một task riêng biệt, không có race condition, không block lẫn nhau.

**Retry với backoff exponential - Qdrant worker (5 lần):**

| Lần thất bại | Chờ trước khi retry |
|-------------|---------------------|
| 1 | 60 giây |
| 2 | 120 giây |
| 3 | 240 giây |
| 4 | 480 giây |
| 5 | -> FAILED (dừng tự động retry) |

**Retry - Callback worker (10 lần, ~8.5 giờ tổng):**

| Lần thất bại | Chờ trước khi retry |
|-------------|---------------------|
| 1 | 60 giây |
| 2 | 120 giây |
| ... | 30s × 2^n |
| 10 | -> FAILED vĩnh viễn |

`taskId` trong callback payload đóng vai trò idempotency key - ABP dùng để bỏ qua nếu nhận trùng.

Task FAILED có thể reset thủ công qua `POST /ingest/tasks/{task_id}/reset`.

---

## Cấu hình hệ thống

Biến cấu hình của module khai báo tại `app_modules/qdrant_ingestor/setting.py`, đọc từ môi trường. PostgreSQL và FalkorDB khai báo tại `shared/core/setting.py`.

### Qdrant & Ollama

| Biến | Mặc định | Mô tả |
|------|----------|-------|
| `QDRANT_URL` | `http://<host>:<port>` | Qdrant REST endpoint |
| `QDRANT_API_KEY` | `<password>` | API key |
| `QDRANT_COLLECTION` | `qi_docs` | Collection tài liệu ingest |
| `QDRANT_SKILLS_COLLECTION` | `qi_skills` | Collection Skill Registry |
| `QDRANT_PROPOSAL_COLLECTION` | `sp_software_proposal` | Collection Software Proposal |
| `QDRANT_VECTOR_SIZE` | `2560` | Số chiều vector (phụ thuộc embedding model) |
| `QDRANT_EMBED_MODEL` | `qwen3-embedding:4b` | Model embedding trên Ollama |
| `QDRANT_OLLAMA_URL` | `http://<host>:<port>` | Ollama server |

### PostgreSQL

| Biến | Mặc định | Mô tả |
|------|----------|-------|
| `POSTGRES_HOST` | `<host>` | Host PostgreSQL |
| `POSTGRES_PORT` | `8003` | Port |
| `POSTGRES_USER` | `<username>` | Username |
| `POSTGRES_PASSWORD` | `<password>` | Password |
| `POSTGRES_DB` | `rrc_machine_learning` | Database |

### FalkorDB

| Biến | Mặc định | Mô tả |
|------|----------|-------|
| `FALKOR_HOST` | `<host>` | Host FalkorDB |
| `FALKOR_PORT` | `8004` | Port |
| `FALKOR_PASSWORD` | `<password>` | Password |
| `FALKOR_GRAPH_NAME` | `qi_graph` | Tên đồ thị mặc định |

---

## API Endpoints

### Document Ingest

| Method | Path | Mô tả |
|--------|------|-------|
| `POST` | `/ingest` | Nhận DTO từ ABP, tạo IngestTask, trả về 202 Accepted |
| `GET` | `/ingest/tasks/{task_id}` | Truy vấn trạng thái task |
| `POST` | `/ingest/tasks/{task_id}/reset` | Reset task FAILED về PENDING để retry thủ công |

### Skill Registry

| Method | Path | Mô tả |
|--------|------|-------|
| `POST` | `/skills` | Tạo hoặc cập nhật skill (upsert theo `name`) |
| `GET` | `/skills/search` | Tìm kiếm skill phù hợp với prompt người dùng |

### Software Proposal

| Method | Path | Mô tả |
|--------|------|-------|
| `POST` | `/proposals` | Upsert proposal + kiểm tra trùng lặp + phân tích LLM → 201 |
| `GET` | `/proposals/search` | Semantic search; optional filter `department`, `status` |
| `GET` | `/proposals/{ssms_id}` | Lấy proposal đang `active` theo SSMS ID |

**POST `/ingest` - Request body (camelCase, theo chuẩn ABP):**

```json
{
  "fileName": "onboarding.md",
  "fileContent": "# Tiêu đề\n\nNội dung tài liệu...",
  "permission": "internal",
  "callbackUrl": "https://abp-host/api/ingest/callback",
  "abpEntityId": "123"
}
```

> `callbackUrl` và `abpEntityId` là optional. Ingestor tự sinh `taskId`, `versionNum`, `contentHash`.

**POST `/ingest` - Response (202 Accepted):**

```json
{
  "taskId": "550e8400-e29b-41d4-a716-446655440000",
  "message": "Accepted"
}
```

**GET `/ingest/tasks/{task_id}` - Response:**

```json
{
  "taskId": "550e8400-...",
  "fileName": "onboarding.md",
  "sourceId": "onboarding.md",
  "versionNum": 3,
  "target": 1,
  "qdrantStatus": 2,
  "falkorStatus": null,
  "chunkCount": 17,
  "qdrantError": null,
  "falkorError": null,
  "createdAt": "2026-04-22T09:00:00+00:00",
  "updatedAt": "2026-04-22T09:00:05+00:00"
}
```

> `qdrantStatus` / `falkorStatus`: `0` = PENDING, `1` = PROCESSING, `2` = DONE, `3` = FAILED

**Callback về ABP (khi pipeline hoàn tất):**

```json
{
  "taskId": "550e8400-...",
  "sourceName": "onboarding.md",
  "status": "succeeded",
  "abpEntityId": "123",
  "errorMessage": null
}
```

> `status`: `"succeeded"` hoặc `"failed"`. `abpEntityId` được echo lại từ request (pass-through).

---

**POST `/skills` - Request body:**

```json
{
  "name": "lookup_part",
  "description": "Tra cứu thông tin linh kiện theo mã part và năm sản xuất. Dùng khi người dùng hỏi về tồn kho, giá, thông số kỹ thuật của một part number.",
  "permission": "internal",
  "apiUrl": "http://erp-host/api/parts",
  "httpMethod": "GET",
  "payloadSchema": {
    "type": "object",
    "properties": {
      "partNo": { "type": "string", "description": "Mã part number" },
      "year":   { "type": "integer", "description": "Năm sản xuất" }
    },
    "required": ["partNo", "year"]
  },
  "responseDescription": "Thông tin linh kiện: tên, tồn kho, đơn giá",
  "examplePrompts": [
    "Part ABC-1234 năm 2023 còn hàng không?",
    "Cho tôi biết giá linh kiện XYZ-999"
  ],
  "isActive": true
}
```

**POST `/skills` - Response (201 Created):**

```json
{
  "skillId": "3f2504e0-4f89-11d3-9a0c-0305e82c3301",
  "message": "OK"
}
```

> `skillId` là UUID v5 deterministic từ `name` - upsert cùng `name` sẽ ghi đè skill cũ.

**GET `/skills/search` - Query params:**

```
GET /skills/search?query=Linh+kiện+ABC-1234+năm+2023+còn+hàng+không%3F&permission=internal&limit=5&scoreThreshold=0.5
```

| Param | Bắt buộc | Mặc định | Mô tả |
|-------|----------|----------|-------|
| `query` | ✅ | - | Câu hỏi / prompt người dùng |
| `permission` | ⬜ | `null` | Lọc theo permission (bỏ qua = tất cả) |
| `limit` | ⬜ | `5` | Số kết quả tối đa (1–20) |
| `scoreThreshold` | ⬜ | `0.5` | Ngưỡng similarity tối thiểu (0.0–1.0) |

**GET `/skills/search` - Response:**

```json
{
  "results": [
    {
      "skillId": "3f2504e0-...",
      "score": 0.92,
      "name": "lookup_part",
      "description": "Tra cứu thông tin linh kiện...",
      "permission": "internal",
      "apiUrl": "http://erp-host/api/parts",
      "httpMethod": "GET",
      "payloadSchema": { ... },
      "responseDescription": "Thông tin linh kiện: tên, tồn kho, đơn giá",
      "examplePrompts": ["..."],
      "isActive": true
    }
  ]
}
```

> Agent dùng `payloadSchema` từ kết quả search để biết cần extract tham số nào từ prompt.

**POST `/proposals` - Request body:**

```json
{
  "ssmsId": 1001,
  "title": "Hệ thống quản lý nghỉ phép tự động",
  "goal": "Tự động hóa quy trình xét duyệt nghỉ phép, giảm thời gian xử lý thủ công",
  "currentProcess": "Nhân viên nộp đơn giấy, quản lý ký tay, HR nhập liệu thủ công",
  "expectedProcess": "Nhân viên submit form online, hệ thống tự routing theo cấp bậc, HR nhận kết quả tự động",
  "userExplanation": "Đây là yêu cầu cấp bách vì mùa hè nhân viên xin nghỉ nhiều",
  "department": "HR",
  "priority": "High"
}
```

**POST `/proposals` - Response (201 Created):**

```json
{
  "proposalId": "3f2504e0-4f89-11d3-9a0c-0305e82c3301",
  "versionNum": 1,
  "similarProposals": [
    { "ssmsId": 998, "title": "Hệ thống xin nghỉ phép online", "score": 0.89 }
  ],
  "analysis": {
    "missingRequirements": [
      "Chưa mô tả quy trình khi quản lý từ chối đơn",
      "Chưa định nghĩa SLA phê duyệt tối đa"
    ],
    "rewrittenRequirement": "Xây dựng module quản lý nghỉ phép trên web: nhân viên tạo đơn online, hệ thống routing tự động theo org chart, quản lý approve/reject với thông báo email, HR xuất báo cáo hàng tháng. SLA: phê duyệt trong 24h làm việc."
  }
}
```

**GET `/proposals/search` - Query params:**

```
GET /proposals/search?query=nghỉ+phép&department=HR&status=active&limit=5&scoreThreshold=0.5
```

| Param | Bắt buộc | Mặc định | Mô tả |
|-------|----------|----------|-------|
| `query` | ✅ | - | Câu hỏi / từ khóa tìm kiếm |
| `department` | ⬜ | `null` | Lọc theo phòng ban |
| `status` | ⬜ | `active` | Lọc theo trạng thái (`active` / `archived`) |
| `limit` | ⬜ | `5` | Số kết quả tối đa (1–20) |
| `scoreThreshold` | ⬜ | `0.5` | Ngưỡng similarity tối thiểu (0.0–1.0) |

---

## Triển khai Docker

**Build từ source (dev):**

```bash
docker-compose -f app_modules/qdrant_ingestor/docker-compose.yaml up --build
```

**Chạy production (dùng image registry):**

```bash
docker-compose -f app_modules/qdrant_ingestor/docker-compose-product.dev.yaml up -d
```

**Build image thủ công:**

```bash
docker build -t my-servicey-qdrant-ingestor -f app_modules/qdrant_ingestor/Dockerfile .
```

Port map: `8010` (host) -> `8010` (container)

**Cấu hình compose production mẫu:**

```yaml
services:
  fastapi:
    image: 172.xxx.51.5:5000/my-servicey-qdrant-ingestor
    container_name: my-servicey-qdrant-ingestor
    ports:
      - "8010:8010"
    extra_hosts:
      - "host.docker.internal:host-gateway"
    environment:
      - PYTHONPATH=/my-servicey-service
      - QDRANT_URL=http://host.docker.internal:8001
      - QDRANT_API_KEY=<password>
      - QDRANT_COLLECTION=qi_docs
      - QDRANT_SKILLS_COLLECTION=qi_skills
      - QDRANT_PROPOSAL_COLLECTION=sp_software_proposal
      - QDRANT_VECTOR_SIZE=2560
      - QDRANT_EMBED_MODEL=qwen3-embedding:4b
      - QDRANT_OLLAMA_URL=http://host.docker.internal:11434
      - POSTGRES_HOST=host.docker.internal
      - POSTGRES_PORT=8003
      - POSTGRES_USER=<username>
      - POSTGRES_PASSWORD=<password>
      - POSTGRES_DB=rrc_machine_learning
      - FALKOR_HOST=host.docker.internal
      - FALKOR_PORT=8004
      - FALKOR_PASSWORD=<password>
      - FALKOR_GRAPH_NAME=qi_graph
    command: >
      sh -c "uvicorn app_modules.qdrant_ingestor.main:app --host 0.0.0.0 --port 8010"
```

> **Lưu ý `extra_hosts`:** Khi container và các service (Qdrant, PostgreSQL, FalkorDB) chạy cùng một máy chủ Linux, dùng `host.docker.internal:host-gateway` để container trỏ về host machine thay vì IP cứng. Cách này hoạt động trên Linux Docker Engine; không cần `network_mode: host`.

---

## Cơ sở dữ liệu

### PostgreSQL - Bảng `qi_ingest_tasks`

Bảng trung tâm lưu trạng thái pipeline. Cần tạo thủ công trước khi chạy module:

```sql
CREATE TABLE qi_ingest_tasks (
    id               UUID        PRIMARY KEY DEFAULT gen_random_uuid(),

    task_id          UUID        NOT NULL,
    source_id        TEXT        NOT NULL,
    file_name        TEXT        NOT NULL DEFAULT '',
    file_content     TEXT,
    version_num      INT         NOT NULL,
    content_hash     VARCHAR(64) NULL,
    chunk_count      INT         NULL,
    prev_chunk_count INT         NULL,
    permission       VARCHAR(256) NOT NULL,
    target           SMALLINT    NOT NULL,
    abp_entity_id    VARCHAR(100) NULL,

    callback_url          TEXT        NULL,
    callback_status       SMALLINT    NOT NULL DEFAULT 0,
    callback_attempts     INT         NOT NULL DEFAULT 0,
    callback_error        VARCHAR(2000) NULL,
    callback_next_retry   TIMESTAMPTZ  NULL,

    qdrant_status    SMALLINT    NULL,
    qdrant_retry     INT         NOT NULL DEFAULT 0,
    qdrant_next_retry TIMESTAMPTZ NULL,
    qdrant_error     VARCHAR(2000) NULL,

    falkor_status    SMALLINT    NULL,
    falkor_retry     INT         NOT NULL DEFAULT 0,
    falkor_next_retry TIMESTAMPTZ NULL,
    falkor_error     VARCHAR(2000) NULL,

    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at       TIMESTAMPTZ NULL,

    CONSTRAINT uq_qi_ingest_tasks_task_id        UNIQUE (task_id),
    CONSTRAINT uq_qi_ingest_tasks_source_version UNIQUE (source_id, version_num)
);

CREATE INDEX ix_qi_ingest_tasks_qdrant_worker
    ON qi_ingest_tasks (qdrant_status, target, qdrant_next_retry)
    WHERE qdrant_status IN (0, 3);

CREATE INDEX ix_qi_ingest_tasks_falkor_worker
    ON qi_ingest_tasks (falkor_status, qdrant_status, target, falkor_next_retry)
    WHERE falkor_status IN (0, 3);

CREATE INDEX ix_qi_ingest_tasks_callback
    ON qi_ingest_tasks (callback_status, callback_attempts)
    WHERE callback_status IN (0, 2);
```

> Nếu bảng đã tạo từ phiên bản cũ, chạy migration:
> ```sql
> ALTER TABLE qi_ingest_tasks
>     ADD COLUMN IF NOT EXISTS file_content        TEXT,
>     ADD COLUMN IF NOT EXISTS file_name           TEXT NOT NULL DEFAULT '',
>     ADD COLUMN IF NOT EXISTS abp_entity_id       VARCHAR(100),
>     ADD COLUMN IF NOT EXISTS callback_next_retry TIMESTAMPTZ;
> ```

### Qdrant - Collection `qi_docs`

Collection tự động được tạo khi khởi động nếu chưa tồn tại (COSINE distance, vector size theo `QDRANT_VECTOR_SIZE`).

> Biến môi trường: `QDRANT_COLLECTION` (mặc định: `qi_docs`)

Payload của mỗi point:

| Field | Kiểu | Mô tả |
|-------|------|-------|
| `source_id` | string | Correlation key từ ABP |
| `file_name` | string | Tên file gốc |
| `version_num` | int | Phiên bản ingest |
| `chunk_id` | int | Thứ tự chunk trong version |
| `permission` | string | Quyền truy cập (đã resolved bởi ABP) |
| `h1`–`h6` | string\|null | Heading context của chunk |
| `page_content` | string | Nội dung chunk |
| `content_type` | string | Luôn là `"text"` |
| `language` | string | Luôn là `"vi"` |

### Qdrant - Collection `qi_skills`

Collection lưu **Skill Registry** - mỗi skill là 1 Qdrant point, tự động tạo khi khởi động.

> Biến môi trường: `QDRANT_SKILLS_COLLECTION` (mặc định: `qi_skills`)

Payload của mỗi point:

| Field | Kiểu | Mô tả |
|-------|------|-------|
| `name` | string | Tên skill - dùng làm seed cho Point ID (UUID v5, idempotent upsert) |
| `description` | string | Mô tả khi nào dùng skill - **field được embed** |
| `permission` | string | Phân quyền truy cập |
| `api_url` | string | Endpoint đầy đủ |
| `http_method` | string | `GET` / `POST` / `PUT` / `PATCH` / `DELETE` |
| `payload_schema` | object | JSON Schema tham số đầu vào - agent dùng để extract params từ prompt |
| `response_description` | string | Mô tả kết quả trả về |
| `example_prompts` | string[] | Câu hỏi mẫu - cũng được embed để tăng độ chính xác |
| `is_active` | bool | Bật/tắt skill |

**Văn bản được embed** = `name + description + example_prompts` (nối nhau).

---

### Qdrant - Collection `sp_software_proposal`

Collection lưu **Software Proposal Registry** - mỗi version của proposal là một Qdrant point riêng. Tự động tạo khi khởi động.

> Biến môi trường: `QDRANT_PROPOSAL_COLLECTION` (mặc định: `sp_software_proposal`)

Payload của mỗi point:

| Field | Kiểu | Mô tả |
|-------|------|-------|
| `ssms_id` | int | ID đề xuất từ hệ thống ABP |
| `version_num` | int | Phiên bản (tăng dần khi update) |
| `title` | string | Tiêu đề đề xuất - **được embed** |
| `goal` | string | Mục tiêu - **được embed** |
| `current_process` | string | Quy trình hiện tại - **được embed** |
| `expected_process` | string | Quy trình mong đợi - **được embed** |
| `user_explanation` | string | Giải thích thêm (lưu payload, không embed) |
| `department` | string | Phòng ban - dùng cho filter tìm kiếm |
| `priority` | string | Mức ưu tiên từ ABP |
| `status` | string | `"active"` hoặc `"archived"` |

**Point ID**: UUID v5 từ `"proposal:{ssms_id}:{version_num}"` - mỗi version là point riêng, version cũ đổi `status → archived` thay vì bị xóa.

**Văn bản được embed** = `title + goal + current_process + expected_process` (nối nhau).

---

### FalkorDB - Graph `qi_graph`

Lưu quan hệ tài liệu dạng đồ thị: `Topic -> Document -> Version -> Chunk`. Sử dụng khi `target = QDRANT_FALKOR` (đang phát triển).

---

## Dependencies chính

| Thư viện | Mục đích |
|---------|---------|
| `langchain-text-splitters` | `MarkdownHeaderTextSplitter`, `RecursiveCharacterTextSplitter` |
| `langchain-ollama` | Kết nối Ollama để embed văn bản |
| `qdrant-client` | Upsert và truy vấn Qdrant |
| `psycopg2-binary` | Kết nối PostgreSQL, `ThreadedConnectionPool` |
| `falkordb` | Kết nối FalkorDB (Redis-based graph DB) |
| `httpx` | HTTP callback về ABP |
| `fastapi` | REST API server |
| `pandas` | Xử lý dữ liệu đầu ra |

---

## Hướng phát triển

- **FalkorDB versioning hoàn chỉnh:** Hiện tại `falkor-worker` đã có khung, phần ghi đồ thị (`version_service`) đang được implement. Khi hoàn thành sẽ cho phép truy vấn quan hệ giữa các tài liệu, phát hiện tài liệu thay thế/tham chiếu nhau.

- **Reliable callback:** Đã implement at-least-once với exponential backoff (tối đa 10 lần, ~8.5 giờ tổng). `taskId` trong payload là idempotency key để ABP dedup nếu nhận trùng. Nếu cần scale hơn: outbox pattern hoặc message broker (RabbitMQ / Redis Streams).

- **Tìm kiếm kết hợp sparse + dense:** Kết hợp BM25 (từ khóa) và vector similarity để tăng độ chính xác khi người dùng biết chính xác tên điều khoản, mã tài liệu.

- **Phân quyền động tại query time:** Hiện tại `permission` được lưu trong Qdrant payload và filter khi tìm kiếm. Hướng tiếp theo là tích hợp với ABP permission system để filter tự động theo user/role.

- **Hỗ trợ định dạng khác:** Mở rộng ingestor nhận thêm PDF, DOCX bên cạnh Markdown hiện tại - ABP hoặc một preprocessing service chuyển đổi sang Markdown trước khi gửi DTO.

- **Agent tích hợp Skill Registry:** `POST /skills/search` trả về `payloadSchema` để agent (LLM) tự biết cần extract tham số gì từ prompt - không cần hardcode tool definition trong code agent.
