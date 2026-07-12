# Phân Tích & Thiết Kế Hệ Thống - Template Dev

> **Cách dùng file này:** Điền vào các mục `[...]` và `<!-- TODO -->` trước khi bắt tay code.
> Mỗi mục đánh dấu `[TBD]` là phần dev cần xác nhận/điền thêm với BA/tech lead.

---

## 1. Danh sách chức năng

| ID | Tên chức năng | Mô tả ngắn | Người phụ trách |
|----|--------------|------------|----------------|
| F1 | Dán nhãn dữ liệu | Import ảnh + nhãn, gán nhãn thủ công trên UI | [TBD] |
| F2 | Duyệt dữ liệu dán nhãn | Upload file nén, workflow phê duyệt nhiều bước | [TBD] |
| F3 | Huấn luyện tự động | Sau phê duyệt → tự động trigger huấn luyện model | [TBD] |
<!-- TODO: Thêm chức năng nếu có -->

---

## 2. Kiến trúc kỹ thuật

### Stack

| Lớp | Công nghệ | Ghi chú |
|-----|-----------|---------|
| Backend | C#, ABP Framework .NET 8 | Xử lý nghiệp vụ chính |
| AI/ML Worker | Python | YOLOV8 Ultralytics, Poppler |
| Frontend | jQuery, DevExtreme, TypeScript | |
| Database | SQL Server (`rrc_database`, `Production`) | |
| Database phụ | PostgreSQL | [TBD - dùng cho module nào?] |
| OCR | Thư viện OCR (C#) | Dùng trong trích xuất bản vẽ |

### Sơ đồ thành phần

```
┌─────────────────────────────────────────────────┐
│                   Frontend (TS/jQuery)           │
│   [Giao diện dán nhãn]  [Duyệt]  [Training UI]  │
└──────────────┬──────────────────────────────────┘
               │ HTTP/REST
┌──────────────▼──────────────────────────────────┐
│            ABP Backend (C# .NET 8)               │
│  ┌──────────┐  ┌──────────┐  ┌────────────────┐ │
│  │ F1: Label│  │F2: Review│  │  F3: Training  │ │
│  │  Module  │  │  Module  │  │    Trigger     │ │
│  └──────────┘  └──────────┘  └───────┬────────┘ │
└───────────────────────┬──────────────┼──────────┘
                        │              │ gRPC/HTTP
               ┌────────▼──────────────▼──────────┐
               │      SQL Server (rrc_database)    │
               └───────────────────────────────────┘
                              │
               ┌──────────────▼──────────────────┐
               │    Python Worker (YOLOv8)        │
               │  - Nhận job từ queue/trigger     │
               │  - Chạy training                 │
               │  - Ghi kết quả về DB             │
               └─────────────────────────────────┘
```

---

## 3. Phân quyền

| Chức năng | Assembly | ISM Soft | Ghi chú |
|-----------|----------|----------|---------|
| F1 - Dán nhãn | Sửa / Xem | Sửa / Xem | |
| F2 - Duyệt dữ liệu | Sửa / Xem | Sửa / Xem | ISM là bước phê duyệt cuối |
| F3 - Huấn luyện | ✗ | Sửa / Xem | Chỉ ISM Soft |
| Quản lý model | ✗ | Sửa / Xem | |

> Implement quyền qua ABP Permission hoặc Role Guard - không hardcode.

---

## 4. Luồng dữ liệu tổng quát

```
[User upload ảnh/PDF]
        │
        ▼
[Convert → WEBP/PNG] ── (Poppler nếu PDF)
        │
        ▼
[Lưu file lên server / storage]
        │
        ├─── F1: Hiển thị lên UI dán nhãn
        │
        └─── F2: Gói nhãn → Upload → Duyệt workflow
                        │
                        ▼ (approved)
                 F3: Trigger training job
                        │
                        ▼
                 Python Worker chạy YOLOv8
                        │
                        ▼
                 Ghi model output → DB / file storage
```

---

## 5. Chi tiết từng chức năng

### F1 - Dán nhãn dữ liệu

#### Input / Output

| | Mô tả |
|--|-------|
| Input | File ảnh (WEBP, PNG, JPG, JPEG, BMP) hoặc PDF; file nhãn kèm theo (nếu có) |
| Output | Bộ nhãn (label set) được lưu vào DB |
| Format nhãn | [TBD - YOLO format `.txt`? JSON? Xác nhận với BA] |

#### Các bước xử lý

```
1. User chọn file ảnh/PDF → upload lên server
2. Nếu PDF → Poppler chuyển từng trang thành ảnh
3. Lưu ảnh vào [TBD: đường dẫn storage]
4. Hiển thị ảnh lên canvas (khu vực xanh lá)
5. User vẽ bounding box / chọn nhãn từ danh sách (khu vực xanh dương)
6. Lưu nhãn theo format [TBD] vào DB
7. Hiển thị danh sách ảnh đã nhãn (khu vực vàng)
```

#### API Endpoints (cần implement)

| Method | Endpoint | Body | Response |
|--------|----------|------|----------|
| POST | `/api/label/upload` | `multipart/form-data` (file) | `{ imageId, imageUrl }` |
| GET | `/api/label/images` | - | `[{ imageId, url, labeled }]` |
| POST | `/api/label/save` | `{ imageId, labels: [...] }` | `{ success }` |
| GET | `/api/label/export/{imageId}` | - | file nhãn |
<!-- TODO: Thêm endpoint nếu cần -->

#### Database

```sql
-- [TBD: Điền tên bảng theo convention rrc_database]
CREATE TABLE [dbo].[label_images] (
    Id          UNIQUEIDENTIFIER PRIMARY KEY DEFAULT NEWID(),
    FileName    NVARCHAR(500)   NOT NULL,
    FilePath    NVARCHAR(1000)  NOT NULL,
    Status      NVARCHAR(50)    NOT NULL DEFAULT 'unlabeled',  -- unlabeled | labeled
    CreatedBy   NVARCHAR(100),
    CreatedAt   DATETIME2       DEFAULT GETUTCDATE()
);

CREATE TABLE [dbo].[label_annotations] (
    Id          UNIQUEIDENTIFIER PRIMARY KEY DEFAULT NEWID(),
    ImageId     UNIQUEIDENTIFIER REFERENCES label_images(Id),
    LabelClass  NVARCHAR(200)   NOT NULL,
    BBoxData    NVARCHAR(MAX),  -- JSON: { x, y, w, h } hoặc YOLO format
    CreatedBy   NVARCHAR(100),
    CreatedAt   DATETIME2       DEFAULT GETUTCDATE()
);
```

---

### F2 - Duyệt dữ liệu dán nhãn

#### Input / Output

| | Mô tả |
|--|-------|
| Input | File nén (zip/tar) chứa ảnh + nhãn |
| Output | Dataset được phê duyệt, sẵn sàng đưa vào training |
| Format file nén | [TBD - Xác định cấu trúc thư mục bên trong zip] |

#### Workflow phê duyệt

```
[Nhân viên Assembly]
  └─ Upload file nén → tạo review request (status: PENDING)
           │
           ▼
[Người kiểm tra dữ liệu đầu vào]
  └─ Kiểm tra format, tính hợp lệ → Approve/Reject
     - Reject → thông báo lại Assembly, kết thúc
     - Approve → chuyển lên ISM
           │
           ▼
[ISM Soft]
  └─ Phê duyệt cuối → status: APPROVED
     - APPROVED → trigger F3 (training job)
     - Reject → thông báo, kết thúc
```

#### API Endpoints

| Method | Endpoint | Body | Response |
|--------|----------|------|----------|
| POST | `/api/review/upload` | `multipart/form-data` (zip) | `{ requestId }` |
| GET | `/api/review/list` | - | `[ReviewRequest]` |
| POST | `/api/review/{id}/approve` | `{ note? }` | `{ status }` |
| POST | `/api/review/{id}/reject` | `{ reason }` | `{ status }` |
| GET | `/api/review/{id}/status` | - | `{ step, status, history }` |

#### Database

```sql
CREATE TABLE [dbo].[review_requests] (
    Id              UNIQUEIDENTIFIER PRIMARY KEY DEFAULT NEWID(),
    FilePath        NVARCHAR(1000)  NOT NULL,
    CurrentStep     INT             NOT NULL DEFAULT 1,  -- 1: data checker, 2: ISM
    Status          NVARCHAR(50)    NOT NULL DEFAULT 'PENDING',
    SubmittedBy     NVARCHAR(100),
    CreatedAt       DATETIME2       DEFAULT GETUTCDATE()
);

CREATE TABLE [dbo].[review_history] (
    Id          UNIQUEIDENTIFIER PRIMARY KEY DEFAULT NEWID(),
    RequestId   UNIQUEIDENTIFIER REFERENCES review_requests(Id),
    Step        INT             NOT NULL,
    Action      NVARCHAR(20)    NOT NULL,  -- APPROVE | REJECT
    ActorId     NVARCHAR(100),
    Note        NVARCHAR(1000),
    ActedAt     DATETIME2       DEFAULT GETUTCDATE()
);
```

#### Email thông báo

> Gửi email tại các bước: upload thành công, approve/reject từng step.

| Sự kiện | Gửi đến | Template |
|---------|---------|---------|
| Upload thành công | Người kiểm tra bước 1 | [TBD] |
| Bước 1 Approve | ISM Soft | [TBD] |
| Bước 1/2 Reject | Người upload | [TBD] |
| ISM Approve (final) | Người upload + ISM | [TBD] |

---

### F3 - Huấn luyện tự động

#### Input / Output

| | Mô tả |
|--|-------|
| Input | Dataset đã phê duyệt (từ F2) + cấu hình training |
| Output | File model (.pt) + metrics, ghi vào storage và DB |

#### Các bước xử lý

```
1. F2 trigger → tạo training job (status: QUEUED)
2. Python Worker nhận job từ queue / polling DB
3. Giải nén dataset vào thư mục training tạm
4. Load cấu hình training (epochs, batch_size, model_base, ...) từ DB
5. Chạy YOLO train:
     model = YOLO('[TBD: base model, e.g. yolov8n.pt]')
     model.train(data=..., epochs=..., batch=...)
6. Ghi kết quả: đường dẫn model .pt, mAP, accuracy → DB
7. Cập nhật job status: COMPLETED / FAILED
8. Gửi email thông báo kết quả
```

#### API Endpoints

| Method | Endpoint | Body | Response |
|--------|----------|------|----------|
| GET | `/api/training/jobs` | - | `[TrainingJob]` |
| GET | `/api/training/jobs/{id}` | - | `{ status, metrics, modelPath }` |
| POST | `/api/training/config` | `{ epochs, batchSize, modelBase }` | `{ configId }` |
| GET | `/api/training/models` | - | `[{ modelId, version, mAP, createdAt }]` |

#### Database

```sql
CREATE TABLE [dbo].[training_jobs] (
    Id              UNIQUEIDENTIFIER PRIMARY KEY DEFAULT NEWID(),
    ReviewRequestId UNIQUEIDENTIFIER REFERENCES review_requests(Id),
    ConfigId        UNIQUEIDENTIFIER,
    Status          NVARCHAR(50) NOT NULL DEFAULT 'QUEUED',
    ModelPath       NVARCHAR(1000),
    Metrics         NVARCHAR(MAX),  -- JSON: { mAP, precision, recall }
    StartedAt       DATETIME2,
    CompletedAt     DATETIME2,
    CreatedAt       DATETIME2 DEFAULT GETUTCDATE()
);

CREATE TABLE [dbo].[training_configs] (
    Id          UNIQUEIDENTIFIER PRIMARY KEY DEFAULT NEWID(),
    Name        NVARCHAR(200),
    Epochs      INT,
    BatchSize   INT,
    ModelBase   NVARCHAR(200),  -- e.g. yolov8n.pt
    ExtraParams NVARCHAR(MAX),  -- JSON
    CreatedBy   NVARCHAR(100),
    CreatedAt   DATETIME2 DEFAULT GETUTCDATE()
);
```

---

## 6. Tích hợp Python Worker

```
ABP Backend                Python Worker
     │                          │
     ├── Insert training_jobs ──►│
     │   (status=QUEUED)         │ Poll DB mỗi [TBD] giây
     │                          │ hoặc nhận signal HTTP
     │                          ├── Lấy job QUEUED
     │                          ├── Update status=RUNNING
     │                          ├── Chạy YOLOv8 train
     │                          ├── Ghi metrics, model path
     │◄─── Update status ────────┤
     │     COMPLETED/FAILED      │
```

> Xác định cơ chế trigger: **polling DB** hay **HTTP callback** từ worker về backend - ghi vào đây sau khi quyết định: [TBD]

---

## 7. Xử lý file đầu vào

| Định dạng | Thư viện | Bước xử lý |
|-----------|---------|-----------|
| PDF | Poppler (Python) | `pdf2image` → danh sách ảnh PNG |
| WEBP, PNG, JPG, JPEG, BMP | - | Dùng trực tiếp |
| File nén (F2) | C# `System.IO.Compression` hoặc Python `zipfile` | Giải nén → validate cấu trúc thư mục |

**Validate định dạng file (F1 upload):**
- Chỉ chấp nhận: `.webp`, `.png`, `.jpg`, `.jpeg`, `.bmp`, `.pdf`
- Giới hạn kích thước: [TBD - MB]
- Giới hạn số file mỗi lần upload: [TBD]

---

## 8. Checklist kiểm thử

### Kiểm thử mã nguồn
- [ ] Chỉ dùng thư viện đã đăng ký (YOLOv8, Poppler, OCR, DevExtreme)
- [ ] Không hardcode credential, connection string
- [ ] Không có SQL injection (dùng parameterized query hoặc ORM)
- [ ] Không duplicate xử lý cùng một logic ở nhiều nơi
- [ ] Tuân thủ naming convention ABP

### Kiểm thử chức năng
- [ ] F1: Upload ảnh → hiển thị đúng lên canvas
- [ ] F1: Dán nhãn → lưu đúng format vào DB
- [ ] F2: Upload zip → validate format đúng/sai → thông báo rõ
- [ ] F2: Workflow approve đủ các bước, đúng thứ tự
- [ ] F2: Email gửi đúng người, đúng sự kiện
- [ ] F3: Sau approve → job tự động tạo
- [ ] F3: Job hoàn thành → model được lưu, metrics ghi vào DB

### Kiểm thử phân quyền
- [ ] Assembly không truy cập được F3
- [ ] ISM Soft truy cập được tất cả
- [ ] User không thuộc nhóm → bị chặn (403)

### Kiểm thử bảo mật
- [ ] Dữ liệu nhạy cảm được mã hóa khi lưu trữ
- [ ] Endpoint yêu cầu xác thực (không anonymous)
- [ ] File upload kiểm tra đuôi file và MIME type

### Môi trường
- [ ] Dev DB tách biệt với Production DB
- [ ] File model training không lưu vào Production DB trong lúc test

---

## 9. Thông tin còn thiếu (cần xác nhận trước khi code)

| # | Mục cần xác nhận | Trạng thái |
|---|-----------------|-----------|
| 1 | Format file nhãn (YOLO `.txt` hay JSON?) | [ ] Chưa xác nhận |
| 2 | Cấu trúc thư mục bên trong file nén (F2) | [ ] Chưa xác nhận |
| 3 | Cơ chế trigger Python Worker (polling hay callback) | [ ] Chưa xác nhận |
| 4 | Giới hạn kích thước / số lượng file upload | [ ] Chưa xác nhận |
| 5 | Base model YOLOv8 sử dụng (nano/small/medium?) | [ ] Chưa xác nhận |
| 6 | Storage file: local disk, NAS, hay cloud? | [ ] Chưa xác nhận |
| 7 | PostgreSQL dùng cho module nào cụ thể? | [ ] Chưa xác nhận |
| 8 | Template email cho từng bước thông báo | [ ] Chưa xác nhận |

---

*Template này cần được điền đầy đủ trước khi bắt đầu sprint.*
