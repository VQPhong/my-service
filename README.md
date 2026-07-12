# Giới thiệu

Rorzy là project tổng hợp về AI của nhóm ISM-Soft RRC, được viết bằng FastAPI và đóng vai trò một MicroService.

Phiên bản Python được sử dụng trong quá trình phát triển là 3.10.11 (Xem thêm tại file cấu hình docker)

## Biến môi trường

| Biến | Mặc định | Mô tả |
|------|----------|-------|
| `DATA_ROOT` | `{project_root}/camera_stream_runtime` | Thư mục lưu dữ liệu runtime (raw frame, boxed image, video, SQLite). |
| `DATA_ROOT_HOST` | Bằng `DATA_ROOT` | Path host tương ứng với `DATA_ROOT` khi chạy trong Docker (dùng để ghi vào DB). |
| `PROJ_DEBUG` | `0` | Đặt `1` để bật chế độ debug. Khi bật, `zone_monitor_camera` lưu frame (mỗi 5 frame/lần) có timestamp lên ảnh; nếu `SAVE_VIDEO=True` cũng xuất video của check window. |

---

## Cài đặt môi trường

Nên cài đặt Anaconda hoặc các chương trình hỗ trợ quản lý môi trường ảo.
Sau khi cài đặt, thực hiện tạo 1 môi trường ảo và chạy lệnh dưới đây:0

```
pip install -r {path-to-requirements.txt}
```

Trong đó, `{path-to-requirements.txt}` là path chứa file requirements.txt của module muốn chạy.

## Chạy chương trình (Local)

Đảm bảo đã clone project về máy. Chạy lệnh sau với `{XXXX}` là port mong muốn:

```
uvicorn {module-main:app} --reload --port {XXXX}
```

Sau khi chạy, truy cập Swagger UI tại:

```
http://127.0.0.1:{port}/docs
```

## Docker

```
python -m uvicorn app_modules.ppe_camera.main:app --reload --port 8001
```

Hoặc dùng docker-compose:

```
docker-compose up --build
```

---

## Các module

| Module | Mô tả | Docs |
|--------|-------|------|
| `ppe_camera` | Giám sát tuân thủ PPE qua camera theo thời gian thực | [README](app_modules/ppe_camera/README.md) |
| `zone_monitor_camera` | Giám sát sự có mặt / vắng mặt nhân viên trong zone theo thời gian thực | [README](app_modules/zone_monitor_camera/README.md) |
| `internal_chatbot` | Chatbot đọc tài liệu nội bộ | [README](app_modules/internal_chatbot/README.md) |
| `qdrant_ingestor` | Ingest tài liệu Markdown vào Qdrant vector DB, callback kết quả về ABP | [README](app_modules/qdrant_ingestor/README.md) |
| `agent_gateway` | Entry point cho tất cả AI agents - async task queue, semantic routing | [README](app_modules/agent_gateway/README.md) |

---

## Cấu trúc mã nguồn

Dự án được tổ chức theo kiến trúc Microservice và Module hóa để dễ dàng mở rộng và bảo trì.

```text
rorzy-service/
├── app_modules/            # Chứa các module ứng dụng cụ thể
│   └── <module_name>/      # Folder module có tên <module_name>
│       ├── main.py         # Entry point: lifecycle, routers, task startup
│       ├── setting.py      # Setting dành riêng cho module hiện tại
│       ├── Dockerfile
│       ├── requirements.txt
│       └── README.md       # Docs chi tiết cho module này
├── shared/                 # Các thành phần dùng chung (Core logic)
│   ├── core/               # Cấu hình hệ thống, settings, paths, shared state
│   ├── db/                 # Connection management ONLY - không chứa query logic
│   │   ├── postgres.py     # PostgresConnection (ThreadedConnectionPool)
│   │   ├── qdrant.py       # QdrantConnection
│   │   ├── falkordb.py     # FalkorDBConnection
│   │   ├── sqlite/         # SQLite connection helpers
│   │   └── ssms/           # SQL Server connection string
│   ├── engine/             # AI Engine (Object Detection, Tracking, Rule định nghĩa)
│   │   └── trackers/       # Các thuật toán tracking (OCSort, ByteTrack, v.v.)
│   ├── interface/          # Khai báo các interface
│   ├── manager/            # Quản lý luồng (Ví dụ: CameraManager, DetectionManager)
│   ├── models/             # Database models
│   ├── repository/         # Base query handlers theo từng DB - không chứa business logic
│   │   ├── postgresql/     # fetch_one, fetch_all, execute (psycopg2 helpers)
│   │   ├── qdrant/         # upsert, search, scroll, set_payload, delete
│   │   ├── falkor/         # query (read Cypher), execute (write Cypher)
│   │   └── ssms/           # Camera config, PPE log repository (SQL Server)
│   ├── routers/            # API Endpoints (FastAPI Routers)
│   ├── schemas/            # Pydantic models (Data validation)
│   ├── services/           # Business logic - xử lý nghiệp vụ, dùng repository để thực hiện query cụ thể, 
│   └── utils/              # Tiện ích bổ trợ - chứa logic ngắn, có tính tái sử dụng cao
└── assets/                 # Assets tĩnh (model config, review docs) - chú ý không commit file nặng lên git
```

### Quy ước đặt tên tài nguyên

Prefix xác định **module gốc* - module sinh ra và sở hữu tài nguyên đó. Module khác có thể đọc/ghi nhưng prefix không đổi.

Format: `{module_prefix}_{tên_tài_nguyên}`

| Module | Prefix | Ví dụ tài nguyên |
|--------|--------|-----------------|
| `qdrant_ingestor` | `qi_` | `qi_docs`, `qi_skills`, `qi_ingest_tasks`, `qi_graph` |
| `software_proposal` (feature trong `qdrant_ingestor`) | `sp_` | `sp_software_proposal`, `sp_survey_sessions` |
| `ppe_camera` | `ppe_` | SQL Server `dbo.Db_PPE_*` (quản lý bởi ABP, ngoài scope) |
| `zone_monitor_camera` | `zm_` | `zm_zone_events` |
| `internal_chatbot` | `ic_` | *(chưa có tài nguyên riêng)* |
| `agent_gateway` | `ag_` | `ag_agent_tasks`, `ag_agents` |
| `poc/` scripts | `poc_` | *(nếu cần tách biệt với production)* |

Tài nguyên hiện có theo quy ước:

| Tài nguyên | DB |
|-----------|-----|
| `qi_docs` | Qdrant |
| `qi_skills` | Qdrant |
| `sp_software_proposal` | Qdrant |
| `ag_agents` | Qdrant |
| `qi_ingest_tasks` | PostgreSQL |
| `sp_survey_sessions` | PostgreSQL |
| `ag_agent_tasks` | PostgreSQL |
| `qi_graph` | FalkorDB |
| `zm_zone_events` | SQLite |

### Nguyên tắc phân tầng

| Tầng | Thư mục | Trách nhiệm |
|------|---------|-------------|
| Connection | `shared/db/` | Kết nối, pool, retry, ping - không có query |
| Base handlers | `shared/repository/{db}/base.py` | Hàm tiện ích chung (fetch_one, upsert…) - không có business logic |
| Business logic | `shared/services/` | Query cụ thể, xử lý nghiệp vụ - dùng base handlers từ repository |

Khi thêm database mới: tạo connection class trong `shared/db/`, tạo folder `shared/repository/{db}/` với `base.py` chứa các hàm handler cơ bản.
