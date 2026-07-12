# Skill: /new-module-docker

Tạo bộ Docker files cho module `$ARGUMENTS` (format: `<module_name> <port>`).

Ví dụ: `/new-module-docker blog_chatbot 8005`

---

## Bước 0 - Xác định Python version

Trước khi tạo Dockerfile, xác định version Python theo thứ tự ưu tiên:

1. **Kiểm tra Dockerfile hiện có**: Đọc `FROM` line trong các `app_modules/*/Dockerfile` - ưu tiên dùng version nhất quán với cả project (ví dụ: `python:3.10-slim-bookworm` nếu toàn bộ project đang dùng `3.10`).
2. **Kiểm tra conda**: Tìm `environment.yml` hoặc `conda-environment.yml` ở project root → đọc field `dependencies: - python=X.Y`.
3. **Kiểm tra venv**: Tìm `pyvenv.cfg` trong thư mục venv đang active → đọc field `version`.
4. **Kiểm tra `.python-version`** ở project root.

> **Nếu không xác định được**: hỏi user "Python version nào cần dùng cho module này?" trước khi tiếp tục.

---

## Bước 1 - Tạo `app_modules/<module_name>/requirements.txt`

Quét toàn bộ code để xác định dependencies thực tế - **không đoán, không thêm package không dùng đến**.

### Cách quét

1. Đọc tất cả file `.py` trong `app_modules/<module_name>/`
2. Với mỗi file được import từ `shared/` (theo `from shared.X import Y`), đọc các file đó để xác định thêm PyPI dependencies của chúng
3. Thu thập tất cả `import X` và `from X import Y` - lọc bỏ:
   - Standard library (os, sys, asyncio, typing, pathlib, v.v.)
   - Internal imports (`shared.*`, `app_modules.*`)
4. Map import name → pip package name:

| Import name | pip package |
|-------------|-------------|
| `cv2` | `opencv-python-headless` |
| `PIL` / `Image` | `Pillow` |
| `sklearn` | `scikit-learn` |
| `yaml` | `PyYAML` |
| `dotenv` | `python-dotenv` |
| `pyodbc` | `pyodbc` |
| `sqlalchemy` | `SQLAlchemy` |
| `fastapi` | `fastapi` |
| `pydantic` | `pydantic` |
| `uvicorn` | `uvicorn` |
| `ultralytics` | `ultralytics` |
| `torch` | `torch` (xem lưu ý CUDA bên dưới) |
| `qdrant_client` | `qdrant-client` |
| `langchain` | `langchain` |

5. Lấy version từ requirements.txt của module khác có dùng cùng package (ví dụ `app_modules/ppe_camera/requirements.txt`). Nếu không tìm được version phù hợp → **không pin version** (ghi tên gói không có `==`).

> **Lưu ý torch/ultralytics**: Nếu module dùng `ultralytics` hoặc `torch`, tham khảo `app_modules/ppe_camera/Dockerfile` để biết cách tách cài CPU-only torch trước requirements.txt. Nếu cần GPU thì xác nhận lại với user.

### Cấu trúc file

Group theo chức năng, thêm comment section:

```
# Core
fastapi==X.X.X
uvicorn==X.X.X
pydantic==X.X.X

# Database (nếu có)
pyodbc==X.X.X

# Vision / ML (nếu có)
...
```

---

## Bước 2 - Tạo `app_modules/<module_name>/Dockerfile`

Dùng `<python_version>` đã xác định ở Bước 0.

**Module không dùng C extension nặng** (không có ultralytics/torch/opencv): dùng single-stage đơn giản:

```dockerfile
FROM python:<python_version>-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    <apt_packages> \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /my-servicey-service

COPY app_modules/<module_name>/requirements.txt app_modules/<module_name>/requirements.txt
RUN pip install --no-cache-dir -r app_modules/<module_name>/requirements.txt

EXPOSE <port>

CMD ["uvicorn", "app_modules.<module_name>.main:app", "--host", "0.0.0.0", "--port", "<port>"]
```

**Module dùng ultralytics/torch/opencv**: tham chiếu `app_modules/ppe_camera/Dockerfile` (multi-stage build với builder + runtime stage, cài CPU torch riêng trước).

### `<apt_packages>` cần thêm tùy dependency

| Nếu module dùng... | Thêm apt package |
|--------------------|-----------------|
| `opencv` | `libgl1 libglib2.0-0` |
| `pyodbc` / kết nối SQL Server | `unixodbc` + `msodbcsql17` (xem ppe_camera/Dockerfile cho lệnh cài msodbcsql17) |
| Không có gì đặc biệt | `build-essential` đủ |

Nếu không chắc package nào cần - đọc error message từ pip install trong image tương tự, hoặc hỏi user.

---

## Bước 3 - Tạo `app_modules/<module_name>/docker-compose.yaml`

```yaml
services:
  fastapi:
    build:
      context: ../../          # QUAN TRỌNG: luôn là project root
      dockerfile: app_modules/<module_name>/Dockerfile
    environment:
      - PYTHONPATH=/my-servicey-service
    container_name: my-servicey-<module_name>
    ports:
      - "<host_port>:<port>"
    volumes:
      - ../../:/my-servicey-service
```

**`<host_port>`**: Kiểm tra `app_modules/<module_name>/README.md` để lấy port mapping. Nếu README chưa tồn tại hoặc không ghi port → hỏi user port nào muốn expose ra host trước khi tiếp tục.

---

## Bước 4 - Tạo `app_modules/<module_name>/docker-compose-product.dev.yaml`

```yaml
services:
  fastapi:
    image: 172.xxx.51.5:5000/my-servicey-service:latest
    environment:
      - PORT=<port>
      - PYTHONPATH=/my-servicey-service
    container_name: my-servicey-<module_name>
    ports:
      - "<host_port>:<port>"
    command: >
      sh -c "uvicorn app_modules.<module_name>.main:app --host 0.0.0.0 --port <port> --reload"
```

---

## Lưu ý quan trọng (đã học từ kinh nghiệm)

- **Build context phải là `../../`** (project root) - Dockerfile cần truy cập cả `app_modules/` và `shared/`. Dùng `.` sẽ lỗi COPY.
- **Volume cũng phải là `../../:/my-servicey-service`** - relative path tính từ vị trí file compose, không phải nơi chạy lệnh.
- **`PYTHONPATH=/my-servicey-service`** bắt buộc để Python import được `app_modules.*` và `shared.*`.
- Module path trong CMD: `app_modules.<module_name>.main:app` (dấu chấm, không phải slash).
