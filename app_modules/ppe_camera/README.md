| Thao tác                                      |
|-----------------------------------------------|
| [<= Quay về file README gốc](../../README.md) |

# Module: ppe_camera

**Entry point:** `app_modules/ppe_camera/main.py`

## Mô tả

Module `ppe_camera` thực hiện giám sát tuân thủ trang bị bảo hộ lao động (PPE - Personal Protective Equipment) qua camera theo thời gian thực. Hệ thống nhận luồng video (file hoặc RTSP), phát hiện người và các trang bị bảo hộ (mũ, găng tay, khẩu trang), theo dõi từng cá nhân xuyên suốt phiên làm việc, và lưu kết quả vi phạm vào cơ sở dữ liệu.

---

## Mục lục

1. [Cài đặt & Chạy](#cài-đặt)
2. [Nguyên lý hoạt động](#nguyên-lý-hoạt-động)
   - 2.1 [Lý thuyết nền tảng](#lý-thuyết-nền-tảng)
   - 2.2 [Kiến trúc Pipeline](#kiến-trúc-pipeline)
   - 2.3 [Quy trình phát hiện PPE](#quy-trình-phát-hiện-ppe)
3. [Cấu hình](#cấu-hình)
4. [API Endpoints](#api-endpoints)
5. [Kết quả đầu ra](#kết-quả-đầu-ra-per-session)
6. [Dependencies chính](#dependencies-chính)
7. [Hướng phát triển](#hướng-phát-triển)

---

## Cài đặt

```
pip install -r app_modules/ppe_camera/requirements.txt
```

## Chạy (Local)

```
uvicorn app_modules.ppe_camera.main:app --reload --port 8001
```

Swagger UI:

```
http://127.0.0.1:8001/docs
```

## Docker

```
docker-compose -f app_modules/ppe_camera/docker-compose.yaml up --build
```

---

## Nguyên lý hoạt động

### Lý thuyết nền tảng

**Mô tả:** Hệ thống sẽ chạy theo lịch phiên được cấu hình sẵn trong SSMS cho từng camera, lưu lại hình ảnh trong quá trình chạy để phát hiện xem nhân viên có mang/không mang mũ, găng tay hoặc khẩu trang không.

Để cho ra kết quả cuối, hệ thống sẽ cần xử lý:

---

**1. AI phát hiện đối tượng (YOLOv8)**

AI được huấn luyện để "biết" người, mũ bảo hộ, găng tay và mặt nạ tại dữ liệu ảnh camera RRC trông ra sao để xác định ngay vị trí từng người và từng thiết bị bảo hộ. Hệ thống chia 2 luồng xử lý: một producer lưu ảnh và một consumer để xử lý ảnh. Kết quả có độ trễ nhất định và chỉ phục vụ báo cáo thống kê, không hỗ trợ xem video theo thời gian thực.

Hệ thống chia việc kiểm tra thành **2 bước lồng nhau:**
- Bước 1 - Tìm người: Quét toàn bộ khung hình, khoanh vùng từng người xuất hiện
- Bước 2 - Kiểm tra PPE: Với mỗi người vừa tìm thấy thuộc khu vực cần theo dõi trên camera, cắt lấy vùng ảnh đó và kiểm tra chi tiết: có mũ, có găng tay, có khẩu trang không?

---

**2. Phân tích tư thế (Pose Estimation)**

AI đôi khi nhầm tay trần với khẩu trang (cùng màu da), hoặc nhầm mũ với găng tay (góc camera lạ). Để giải quyết vấn đề này, hệ thống xác định các điểm khớp (đầu, vai, khuỷu, cổ tay, ...). Sau đó kiểm tra lại vật thể vừa phát hiện như "mũ" hoặc "găng" có thực sự ở vị trí hợp lệ không, nếu không thì bỏ qua do đó là nhận dạng sai.

---

**3. Theo dõi liên tục từng cá nhân - Multi-Object Tracking**

Trong một ca làm việc, cùng một người có thể đi lại, đứng ngồi, bị che khuất rồi xuất hiện lại. Hệ thống gán cho mỗi người một mã số theo dõi duy nhất (track ID) và duy trì nó xuyên suốt phiên làm việc. Nhờ đó có thể tính được: trong phiên  theo dõi hiện tại, người này tuân thủ PPE bao nhiêu phần trăm thời gian - không chỉ tại một thời điểm.

---

## Kiến trúc Pipeline

Hệ thống chạy theo mô hình **Producer -> Consumer** với hai tầng phân tách, giao tiếp qua hàng đợi có giới hạn dung lượng (bounded queue):

```
[CameraManager]  ->  frame_queue (maxsize=2)  ->  [DetectionManager]
                                                        ↓
                                                save_queue (maxsize=10)
                                                        ↓
                                               [_save_worker]  ->  DB + Disk
```

| Tầng | Thành phần | Vai trò |
|------|-----------|---------|
| Producer | `CameraManager` | Đọc frame từ video/RTSP, đẩy vào `frame_queue` |
| Consumer L1 | `DetectionManager._process_camera` | Gom batch -> gọi AI -> theo dõi (tracking) -> đẩy vào `save_queue` |
| Consumer L2 | `DetectionManager._save_worker` | Ghi raw frame + metadata xuống disk và DB |
| Post-session | `FrameSaver.end_session` | Vẽ bbox/annotation -> xuất video MP4 -> tổng hợp DB |

**Backpressure:** Camera tự giảm tốc theo AI - nếu queue đầy (nguồn local file), camera chờ (`await put`). Với luồng RTSP live, camera luôn giữ frame mới nhất bằng cách bỏ frame cũ nhất (`drop oldest`).

**Graceful shutdown:** Khi session kết thúc (theo lịch hoặc video hết), camera gửi một `sentinel` `(None, None, None)` vào queue. `DetectionManager` nhận sentinel -> xử lý hết batch hiện tại -> drain `save_queue` -> gọi `end_session()`.

---

## Quy trình phát hiện PPE

```
Full-res frame
    │
    ├─ Person detection (YOLOv8n, full-res)
    │       YOLO tự letterbox nội bộ -> toạ độ trả về là full-res
    │
    └─ Với mỗi người phát hiện:
            │
            ├─ [Zone inner filter] Chỉ xử lý người có tâm bbox nằm trong
            │       vùng inner zone (PPE_ZONE_INNER_RATIO × zone gốc, co về tâm).
            │       Người ở rìa 30% zone ngoài bị bỏ qua.
            │
            ├─ Cắt crop (asymmetric expand: +30% lên, +5% xuống, +10% hai bên)
            ├─ Letterbox crop -> 640×640
            ├─ Part detection: mũ/đầu trần, găng tay/tay trần, khẩu trang
            ├─ Inverse transform toạ độ -> full-res frame space
            │
            ├─ [Reclassification] hand_bare / face_bare được tự động phân loại
            │       lại dựa trên vị trí so với pose keypoints (COCO-17),
            │       do model hay nhầm lẫn giữa hai class này:
            │       • Gần đầu (kps 0-4) nhưng không gần cổ tay -> face_bare
            │       • Gần cổ tay (kps 9-10) nhưng không gần đầu -> hand_bare
            │       • Gần cả hai hoặc không có -> giữ nguyên class gốc
            │
            └─ [Keypoint validation] Mỗi PPE detection (sau reclassify) được
                    xác thực vị trí giải phẫu qua pose keypoints (COCO-17):
                    • Mũ/đầu trần -> gần keypoints 0-4 (mũi, mắt, tai)
                    • Khẩu trang  -> gần keypoints 0-2 (mũi, mắt)
                    • Găng tay    -> gần keypoints 9-10 (cổ tay)
                    Ngưỡng khoảng cách = PPE_KPS_THRESHOLD_RATIO × chiều cao người.
                    PPE không qua kiểm tra này bị bỏ qua.
```

**Lazy drawing:** Trong lúc chạy, chỉ lưu raw JPEG và metadata số (toạ độ, nhãn, track_id). Toàn bộ annotation (bbox, nhãn, video MP4) được vẽ một lần vào cuối session - tránh làm chậm luồng inference.

---

## Cấu hình

### Biến môi trường

| Biến | Bắt buộc | Ý nghĩa |
|------|----------|---------|
| `SSMS_CONNECTION_STRING` | ✅ | Connection string tới SQL Server (camera config + PPE log) |

Khai báo trong file `.env` ở root project:
```
SSMS_CONNECTION_STRING=DRIVER={ODBC Driver 17 for SQL Server};SERVER=<host>;DATABASE=<db>;UID=<username>;PWD=<password>;TrustServerCertificate=Yes;Connection Timeout=10;
```

### Tham số hệ thống

Khai báo tại `shared/core/setting.py`:

| Biến | Ý nghĩa |
|------|---------|
| `BATCH_SIZE` | Số frame gom lại trước mỗi lần gọi AI (mặc định: 8) |
| `MODEL_TTL` | Thời gian giữ model trong cache (giây) sau lần dùng cuối |
| `CONF_THRESHOLD` | Ngưỡng confidence tối thiểu cho detection |
| `VIDEO_LOOP` | Nếu `True`, video file sẽ lặp lại thay vì kết thúc session |
| `PPE_OK_RATIO_THRESHOLD` | Tỉ lệ frame OK tối thiểu để kết luận người tuân thủ (mặc định: 0.4) |
| `PPE_ZONE_INNER_RATIO` | Tỉ lệ co zone về phía tâm - chỉ phát hiện PPE trong vùng inner (mặc định: 0.7) |

### Cấu trúc cơ sở dữ liệu

#### SQL Server - Input (camera config, đọc khi startup)

Repository: `shared/repository/ssms/camera_repo.py`

| Bảng | Mục đích |
|------|---------|
| `CV_Camera` | Danh sách camera (ID, RTSP path, loại camera `FType=1` cho PPE) |
| `CV_CameraSchedule` | Lịch hoạt động theo giờ của từng camera |
| `CV_CameraZone` | Định nghĩa zone PPE (tọa độ polygon, tên zone) |

#### SQL Server - Output (PPE detection logs, ghi trong quá trình chạy)

Repository: `shared/repository/ssms/ppe_log_repo.py`

| Bảng | Mục đích |
|------|---------|
| `Db_PPE_RunLog` | Log phiên chạy: camera, thời gian bắt đầu/kết thúc |
| `Db_PPE_DetectionLog` | Kết quả detection từng người theo frame |
| `Db_PPE_ImagePath` | Đường dẫn ảnh lưu trên disk |
| `Db_PPE_ViolationSummary` | Tổng hợp vi phạm theo người, theo phiên |

Camera, lịch chạy và định nghĩa phiên được quản lý tập trung trên **SQL Server** và đọc qua `shared/repository/ssms/camera_repo.py` khi khởi động. Mỗi phiên tương ứng với một khung giờ được khai báo trong DB - hệ thống tự bật/tắt theo lịch mà không cần can thiệp thủ công.

---

## API Endpoints

| Method | Path | Mô tả |
|--------|------|-------|
| `POST` | `/control/start-camera` | Kích hoạt tất cả camera (override lịch) |
| `POST` | `/control/stop-camera` | Tắt tất cả camera |
| `POST` | `/ppe/violation/analyze` | Phân tích lại kết quả từ session đã lưu |
| `GET` | `/data/export/all` | Tải xuống toàn bộ session dưới dạng ZIP |
| `DELETE` | `/data/session/{session_id}` | Xoá một session |

---

## Kết quả đầu ra (per session)

Mỗi session tạo ra một thư mục với cấu trúc sau:

```
session_{id}/
├── raw/                   # Frame gốc không có annotation (JPEG)
├── boxed/                 # Frame đã vẽ bbox + nhãn (JPEG)
├── video.mp4              # Video đã annotate toàn bộ session
└── result_detected.json   # Metadata toàn bộ detection theo frame
```

Kết quả tổng hợp (ảnh đại diện per-person, trạng thái OK/NG/warning) được ghi vào database sau khi session kết thúc.

---

## Dependencies chính

| Thư viện | Mục đích |
|---------|---------|
| `ultralytics 8.3.x` | YOLOv8 inference |
| `opencv-python-headless` | Xử lý ảnh, encode JPEG/MP4 |
| `pyodbc` | Kết nối SQL Server |
| `easydict`, `lap`, `filterpy` | OCSort / ByteTrack tracker |

---

## Hướng phát triển

Các tính năng dưới đây đang được xem xét để bổ sung trong các phiên bản tiếp theo, theo hướng tăng giá trị thực tế cho người vận hành và quản lý:

- **Cảnh báo tức thì:** Hiện tại hệ thống lưu kết quả sau khi phiên kết thúc. Hướng tiếp theo là gửi cảnh báo ngay lập tức (qua email nội bộ, email) khi phát hiện vi phạm giúp giám sát viên can thiệp kịp thời.

- **Bản đồ nhiệt vi phạm:** Ap dụng AI phân tích và dự đoán: tổng hợp tất cả vi phạm theo vị trí trong không gian nhà máy để phân tích vị trí nào, tại thời điểm nào có số lần xảy ra vi phạm cao.

- **Chạy trên thiết bị nhỏ gọn:** Tối ưu để hệ thống có thể chạy trực tiếp trên các thiết bị nhúng ngoại vi tại xưởng mà không cần server trung tâm mạnh, giảm chi phí hạ tầng khi cần nhân rộng ra nhiều địa điểm.

- **Tự cải thiện theo thời gian:** Khi giám sát viên đánh dấu các trường hợp AI nhận dạng sai, hệ thống thu thập dữ liệu đó để định kỳ huấn luyện lại mô hình để cải thiện độ chính xác của từng nhà máy cụ thể.
