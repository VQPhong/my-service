# Cấu trúc Project - my-servicey Service

Tài liệu này mô tả kiến trúc các tầng (layers) và quy tắc đặt code mới vào đúng chỗ.
Đọc file này **trước** khi dùng bất kỳ skill nào để tránh đặt code sai tầng.

---

## Tổng quan cấu trúc

```
my-servicey-service/
├── app_modules/          <- Entry point: 1 module = 1 FastAPI app riêng
├── shared/               <- Code dùng chung giữa các module
│   ├── core/             <- Cấu hình, settings, state toàn cục
│   ├── interface/        <- Abstract base classes (contract)
│   ├── engine/           <- AI engine: tracking, chatbot rule engine
│   ├── manager/          <- Orchestrator: điều phối camera + detection
│   ├── repository/       <- Data access layer (SSMS, DB queries)
│   ├── db/               <- Kết nối DB (SQLite, SQL Server, v.v)
│   ├── routers/          <- FastAPI APIRouter theo module
│   ├── schemas/          <- Pydantic request/response models
│   ├── services/         <- Business logic (gọi AI, tính toán)
│   └── utils/            <- Pure helper functions (không side effect)
├── poc/                  <- Proof of concept: thử nghiệm, không production
└── skill_docs/           <- Tài liệu skill (file này)
```

---

## Chi tiết từng tầng

### `app_modules/<module_name>/`

**Vai trò:** Entry point duy nhất của mỗi module. Không chứa business logic.

**Gồm:**
- `main.py` - tạo `FastAPI()`, đăng ký routers, định nghĩa `startup`/`shutdown`
- `Dockerfile`, `docker-compose.yaml`, `docker-compose-product.dev.yaml`
- `requirements.txt` - dependencies riêng của module
- `README.md` - tài liệu module

**Quy tắc:**
- `main.py` chỉ import từ `shared/` - **không** chứa logic detect, query DB, hay tính toán
- Mỗi module là một process độc lập, có thể deploy riêng

---

### `shared/core/`

**Vai trò:** Cấu hình và trạng thái toàn cục.

| File/Folder | Nội dung |
|---|---|
| `setting.py` | Tất cả biến môi trường và hằng số hệ thống (`BATCH_SIZE`, `MODEL_TTL`, ...) |
| `paths.py` | Đường dẫn thư mục output, model |
| `shared_state.py` | `SharedStateRegistry` - lưu `frame_queue`, `session_id`, `zone_polygons` per camera |
| `middleware/` | HTTP middleware (auth, logging) |
| `<module>/config.py` | Config riêng cho module nếu cần tách (vd: `internal_chatbot/config.py`) |
| `<module>/prompt.py` | Prompt template cho LLM module |

**Quy tắc:**
- `setting.py` đọc từ env vars - không hardcode giá trị production
- `shared_state_registry.get(camera_id)` là cách các manager giao tiếp qua state

---

### `shared/interface/`

**Vai trò:** Định nghĩa contract (abstract base class). Code mới phải implement interface, không thay đổi interface.

| File | Interface |
|---|---|
| `detector/base_detector_interface.py` | `BaseDetector` - `detect()` + `detect_batch()` |
| `graph_chatbot/chatbot_rule_interface.py` | `ChatbotRuleInterface` |

**Quy tắc:**
- **Không sửa** interface đã có khi thêm detector mới
- Tạo interface mới khi có loại component hoàn toàn khác

---

### `shared/engine/`

**Vai trò:** AI engine và rule engine - logic xử lý phức tạp không phụ thuộc vào camera cụ thể.

| File/Folder | Nội dung |
|---|---|
| `object_detection.py` | Wrap YOLO inference |
| `object_tracking.py` | Wrap multi-object tracker |
| `trackers/` | OCSort, ByteTrack, StrongSORT implementations |
| `chatbot/` | Rule engine cho graph chatbot |

**Quy tắc:**
- Engine không biết về camera_id hay session - nhận frame, trả kết quả
- Tracker state giữ trong engine, không lộ ra ngoài

---

### `shared/manager/`

**Vai trò:** Orchestrator - điều phối luồng dữ liệu giữa camera và detection.

| File/Folder | Nội dung |
|---|---|
| `camera/camera_manager.py` | Đọc frame từ RTSP/file, đẩy vào `frame_queue` |
| `camera/camera_scheduler_manager.py` | Kiểm tra lịch chạy, bật/tắt camera theo giờ |
| `camera/region_monitor_manager.py` | Monitor theo region (legacy) |
| `detection/detection_manager.py` | Consumer: lấy frame từ queue, gọi detector, lưu kết quả |
| `detection/zone_absence_manager.py` | Consumer nhẹ: chỉ track state change (có/vắng) |

**Quy tắc:**
- Manager giao tiếp qua `shared_state_registry` (queue, state)
- Manager không gọi trực tiếp DB - delegate cho `repository/` hoặc `utils/`
- Thêm manager mới khi có kiểu pipeline mới (không phải thêm logic vào manager cũ)

---

### `shared/repository/`

**Vai trò:** Data access layer - toàn bộ câu query SQL nằm ở đây.

| File | Nội dung |
|---|---|
| `ssms/camera_repo.py` | `get_cameras(ftype)`, `get_schedules()`, `get_zones()`, `get_zone_configs()` |
| `ssms/ppe_log_repo.py` | Ghi kết quả vi phạm PPE vào SQL Server |

**Quy tắc:**
- Không viết SQL string trong `services/` hay `manager/` - luôn qua repository
- `camera_repository` là singleton, import trực tiếp

---

### `shared/db/`

**Vai trò:** Kết nối và khởi tạo DB schema.

| File/Folder | Nội dung |
|---|---|
| `ssms/production_conn.py` | Connection pool đến SQL Server (pyodbc) |
| `sqlite/zone_monitor_conn.py` | SQLite connection + `ensure_db()` tạo bảng |

**Quy tắc:**
- Mỗi loại DB = 1 file connection riêng
- `ensure_db()` pattern: gọi ở `startup` để tạo bảng nếu chưa có
- Module mới cần SQLite → tạo `shared/db/sqlite/<module>_conn.py`

---

### `shared/routers/`

**Vai trò:** FastAPI APIRouter, group theo module.

```
shared/routers/
├── super_common.py            <- /health endpoint, dùng chung mọi module
├── detector/
│   ├── control_routes.py      <- start/stop camera (+ bind_scheduler)
│   ├── analystic_routes.py    <- phân tích lại session
│   ├── recovery_routes.py     <- recovery sau lỗi
│   └── stream_routes.py       <- stream endpoint (legacy)
├── zone_monitor/
│   ├── camera_routes.py
│   └── event_routes.py
├── internal_chatbot/chat.py
└── ...
```

**Quy tắc:**
- Router chỉ: validate input → gọi service/repository → trả response
- Không đặt business logic trong router (ví dụ: tính toán, gọi AI)
- `bind_scheduler(_schedulers)` trả về router đã bind state - pattern dùng khi router cần truy cập runtime state

---

### `shared/schemas/`

**Vai trò:** Pydantic models cho request/response.

**Quy tắc:**
- Group theo module: `schemas/<module>/<module>_models.py`
- Request model: suffix `Request` / `Query`
- Response model: suffix `Response` / `Summary`
- Không đặt business logic trong schema (chỉ field + validator đơn giản)

---

### `shared/services/`

**Vai trò:** Business logic - tính toán, gọi AI, xử lý dữ liệu phức tạp.

| File/Folder | Nội dung |
|---|---|
| `detector/detector_service.py` | Hàm inference YOLO (person, PPE, pose) |
| `detector/base_detect_services.py` | Concrete detector classes implement `BaseDetector` |
| `detector/analyzer_services.py` | Phân tích kết quả session đã lưu |
| `detector/recovery_service.py` | Recovery logic |
| `blog_chatbot/` | RAG pipeline cho blog chatbot |
| `graph_chatbot/` | Graph-based chatbot service |

**Quy tắc:**
- Service không biết về HTTP request/response (không import FastAPI)
- Service gọi được từ cả router lẫn manager
- Hàm inference YOLO luôn `async` (non-blocking)

---

### `shared/utils/`

**Vai trò:** Pure helper functions - không side effect, không gọi DB, không gọi AI.

| Folder | Nội dung |
|---|---|
| `camera/` | ffmpeg reader, draw bbox, save frame, track person, evaluate violation |
| `detector/` | bbox transform, zone geometry, YOLO model cache/loader |
| `images/` | encode/decode ảnh |
| `common/` | encode/decode string, poppler PDF utils |
| `internal_chatbot/` | FAISS embeddings, RAG pipeline |
| `zone_monitor/` | Presence checker (point-in-polygon) |

**Quy tắc:**
- Utils = hàm thuần, có thể unit test dễ dàng
- Không import từ `manager/`, `routers/`, `repository/`
- YOLO model cache (`yolo_models_utils.py`) dùng `MODEL_TTL` từ `setting.py`

---

## Dependency direction (quan trọng)

```
app_modules  →  shared/routers  →  shared/services  →  shared/utils
                      ↓                   ↓
              shared/schemas      shared/repository  →  shared/db
                                         ↓
                               shared/engine / shared/manager
                                         ↓
                                  shared/interface
                                  shared/core
```

**Nguyên tắc:** Tầng trên import tầng dưới, **không bao giờ ngược lại**.
- `utils` không import `services`
- `services` không import `routers`
- `repository` không import `manager`

---

## Chọn tầng khi thêm code mới

| Loại code mới | Đặt vào |
|---|---|
| Endpoint HTTP mới | `shared/routers/<module>/` |
| Request/Response model | `shared/schemas/<module>/` |
| Logic tính toán, gọi AI | `shared/services/<module>/` |
| Helper function thuần | `shared/utils/<module>/` |
| Query SQL mới | `shared/repository/ssms/` |
| Kết nối DB mới | `shared/db/` |
| Loại detector AI mới | `shared/services/detector/base_detect_services.py` |
| Loại manager/pipeline mới | `shared/manager/<domain>/` |
| Biến config / env var | `shared/core/setting.py` |
| Abstract interface mới | `shared/interface/` |
