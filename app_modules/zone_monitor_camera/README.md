| Thao tác                                      |
|-----------------------------------------------|
| [<= Quay về file README gốc](../../README.md) |

# Module: zone_monitor_camera

**Entry point:** `app_modules/zone_monitor_camera/main.py`

## Mô tả

Module `zone_monitor_camera` giám sát sự có mặt / vắng mặt của người trong các vùng không gian (zone) được định nghĩa trước trên camera. Hệ thống phát hiện người, xác định xem họ có đang đứng trong zone hay không, và ghi nhận các sự kiện có mặt / vắng mặt theo thời gian thực vào cơ sở dữ liệu SQLite. Kết quả được dùng để phân tích chuyên cần, kiểm soát vị trí làm việc, hoặc cảnh báo khi vùng trọng yếu không có người.

---

## Mục lục

1. [Cài đặt & Chạy](#cài-đặt)
2. [Nguyên lý hoạt động](#nguyên-lý-hoạt-động)
   - 2.1 [Lý thuyết nền tảng](#lý-thuyết-nền-tảng)
   - 2.2 [Kiến trúc Pipeline](#kiến-trúc-pipeline)
   - 2.3 [Cơ chế ghi nhận sự kiện](#cơ-chế-ghi-nhận-sự-kiện)
3. [Cấu hình](#cấu-hình)
4. [API Endpoints](#api-endpoints)
5. [Cơ sở dữ liệu](#cơ-sở-dữ-liệu)
6. [Dependencies chính](#dependencies-chính)
7. [Hướng phát triển](#hướng-phát-triển)

---

## Cài đặt

```
pip install -r app_modules/zone_monitor_camera/requirements.txt
```

## Chạy (Local)

```
uvicorn app_modules.zone_monitor_camera.main:app --reload --port 8004
```

Swagger UI:

```
http://127.0.0.1:8004/docs
```

---

## Nguyên lý hoạt động

### Lý thuyết nền tảng

**Mô tả:** Hệ thống liên tục xem camera và trả lời một câu hỏi duy nhất: *có người đang đứng trong khu vực camera được theo dõi không?* Mỗi khi trạng thái thay đổi (có người -> vắng người, hoặc vắng người -> có người), hệ thống ghi lại thời điểm đó để tổng hợp báo cáo lịch sử có mặt / không có mặt của nhân viên được theo dõi.

---

**1. AI phát hiện đối tượng (YOLOv8)**

AI được huấn luyện để nhận ra người, trả lời cho câu hỏi __"người này đang đứng ở đâu trên khung hình"__

---

**2. Xác định người có đứng trong vùng không - Kiểm tra điểm trong vùng**

Mỗi "zone" được định nghĩa bằng một đa giác gồm ít nhất 3 điểm để kiểm tra người có đứng trong zone hay không, hệ thống lấy điểm trung tâm cơ thể của người đó và hỏi: *điểm này có nằm bên trong đa giác zone không?*, qua đó xác định câu trả lời cho việc __"Khu vực này có người tại thời điểm X không"__

**Tại sao lấy điểm trung tâm thay vì toàn bộ phần ảnh?**
Nếu người đứng sát ranh giới vùng, phần tay hoặc chân có thể chạm vào zone kề bên - dùng điểm trung tâm đảm bảo chỉ tính người khi họ thực sự đứng *trong* vùng đó.

---

### Kiến trúc Pipeline

```
Camera (RTSP / file)
        │
        ▼
┌──────────────────────┐
│  Đọc frame liên tục  │
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│  AI phát hiện người  │  -> vị trí từng người trong khung hình
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│  Kiểm tra từng zone  │  -> điểm trung tâm người có trong vùng?
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│  Ghi nhận thay đổi   │  chỉ ghi khi trạng thái đổi (có mặt <-> vắng mặt)
└──────────────────────┘
        │
        ▼
     Cơ sở dữ liệu (zone_events)
```

### Cơ chế ghi nhận sự kiện

Hệ thống ghi một bản ghi khi **trạng thái thay đổi**:

```
Có người trong zone  --------------->  Vắng người  --------------->  Có người trở lại
       │                                   │                               │
  ghi: CÓ MẶT                        ghi: VẮNG MẶT                  ghi: CÓ MẶT
  lúc 08:05                          lúc 09:30                      lúc 09:47
```

Kết quả: người dùng biết chính xác từng khoảng thời gian zone đó có/không có người, có thể truy vấn theo ngày, theo ca, theo từng zone cụ thể.

---

## Cấu hình

### Biến môi trường

| Biến | Bắt buộc | Ý nghĩa |
|------|----------|---------|
| `SSMS_CONNECTION_STRING` | ✅ | Connection string tới SQL Server (camera config + zone definitions) |

Khai báo trong file `.env` ở root project:
```
SSMS_CONNECTION_STRING=DRIVER={ODBC Driver 17 for SQL Server};SERVER=<host>;DATABASE=<db>;UID=<username>;PWD=<password>;TrustServerCertificate=Yes;Connection Timeout=10;
```

### Cấu trúc cơ sở dữ liệu

#### SQL Server - Input (camera + zone config, đọc khi startup)

Repository: `shared/repository/ssms/camera_repo.py`

| Bảng | Mục đích |
|------|---------|
| `CV_Camera` | Danh sách camera (ID, RTSP path, loại camera `FType=2` cho zone monitor) |
| `CV_CameraSchedule` | Lịch hoạt động theo giờ của từng camera |
| `CV_CameraZone` | Định nghĩa zone (tọa độ polygon chuẩn hóa `[0, 1]`, tên zone) |

#### SQLite - Output (zone events, ghi realtime)

File: `localdb/sqlite/zone_monitor.db`

| Bảng | Mục đích |
|------|---------|
| `zone_events` | Ghi nhận sự kiện có mặt/vắng mặt theo zone (xem chi tiết bên dưới) |

### Trường dữ liệu camera từ SQL Server

| Trường | Mô tả |
|--------|-------|
| `camera_id` | ID camera (FType=2 là zone monitor camera) |
| `video_path` | Đường dẫn RTSP hoặc file video |
| `zones_info` | Danh sách zone với tên và tọa độ polygon chuẩn hóa `[0, 1]` |
| `schedules` | Khung giờ hoạt động - hệ thống tự bật/tắt theo lịch |

---

## API Endpoints

| Method | Path | Mô tả |
|--------|------|-------|
| `GET` | `/zone-monitor/camera/{camera_id}/ping` | Kiểm tra camera có đang hoạt động không (timeout 5s) |
| `GET` | `/zone-monitor/events/summary` | Lấy tóm tắt có mặt / vắng mặt theo zone, lọc theo thời gian |
| `GET` | `/health` | Health check |

**Ví dụ query summary:**
```
GET /zone-monitor/events/summary?camera_id=cam01&zone_id=zone_A&from_dt=2024-01-01T08:00:00&to_dt=2024-01-01T17:00:00
```

**Response:**
```json
{
  "camera_id": "cam01",
  "zones": [
    {
      "zone_id": "zone_A",
      "total_periods": 3,
      "periods": [
        { "is_absent": false, "period_from": "2024-01-01T08:02:00", "period_to": "2024-01-01T09:15:00" },
        { "is_absent": true,  "period_from": "2024-01-01T09:15:00", "period_to": "2024-01-01T09:45:00" },
        { "is_absent": false, "period_from": "2024-01-01T09:45:00", "period_to": null }
      ]
    }
  ]
}
```

`period_to = null` nghĩa là period đang diễn ra, chưa kết thúc.

---

## Cơ sở dữ liệu

SQLite, file tại `shared/db/zone_monitor.db` (tạo tự động khi startup qua `ensure_db()`):

```sql
CREATE TABLE zone_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id   TEXT    NOT NULL,
    zone_id     TEXT    NOT NULL,
    pose_id     INTEGER,
    is_absent   INTEGER NOT NULL DEFAULT 0,  -- 0: có mặt, 1: vắng mặt
    status      INTEGER NOT NULL DEFAULT 0,  -- 0: NEW, 1: PENDING, 2: SYNCED
    created_at  TEXT    NOT NULL,
    updated_at  TEXT
);

CREATE INDEX idx_zone_events_lookup ON zone_events (camera_id, zone_id, created_at);
```

---

## Dependencies chính

| Thư viện | Mục đích |
|---------|---------|
| `ultralytics` | YOLOv8 person detection |
| `opencv-python-headless` | Xử lý frame video, RTSP |
| `pyodbc` | Kết nối SQL Server (camera config) |
| `fastapi` | REST API server |

---

## Hướng phát triển

Các tính năng dưới đây đang được xem xét, theo hướng tăng giá trị vận hành và mở rộng khả năng phân tích:

- **Phát hiện hành động của nhân viên được theo dõi:** Áp dụng AI phân tích video hoặc sử dụng Pose Estimation để chỉ ra tại khung giờ X -> X', nhân viên đang làm hành động gì.

- **Xem trực tiếp trên màn hình (Live view):** Bổ sung tính năng xem camera realtime với các vùng zone được hiển thị trực quan, màu sắc thay đổi theo trạng thái (xanh = có người, đỏ = vắng), phù hợp cho việc theo dõi toàn bộ mặt bằng từ một màn hình duy nhất.

- **Cảnh báo tức thì khi vắng quá lâu:** Tự động gửi thông báo khi một vùng trọng yếu bị bỏ trống quá thời gian quy định. Giám sát viên nhận cảnh báo qua tin nhắn nội bộ mà không cần ngồi nhìn màn hình liên tục.

- **Báo cáo chuyên cần theo ca / theo ngày:** Dashboard tổng hợp hiển thị tỉ lệ thời gian có mặt tại từng vị trí, so sánh giữa các ngày, xuất file Excel - hỗ trợ bộ phận HR và quản lý xưởng trong đánh giá hiệu suất và lập kế hoạch nhân sự.

- **Phân biệt "vắng thật" và "tạm thời ra ngoài tầm camera":** Hiện tại, nếu người bước ra ngoài góc camera rồi quay lại, hệ thống coi đây là hai người riêng biệt. Hướng tiếp theo là nhận dạng lại cùng một người (có thể là phát hiện qua đặc điểm ngoại hình hoặc dựa theo thiết bị ngoài như RFID) để phân biệt được "vắng mặt" với "di chuyển tạm thời".