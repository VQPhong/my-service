# Bước 0 - Setup (không phải code)

← [Quay lại tổng quan](../sys_analysis_chatbot_agent.md)

Hoàn thành 3 bước này trước khi bắt đầu bất kỳ bước code nào.

---

## 1. Tạo bảng PostgreSQL

Chạy SQL sau trực tiếp trên database (hoặc tạo migration file theo chuẩn dự án):

```sql
CREATE TABLE ca_chat_sessions (
    id          SERIAL       PRIMARY KEY,
    session_id  UUID         NOT NULL DEFAULT gen_random_uuid() UNIQUE,
    username    VARCHAR(100) NOT NULL,
    created_at  TIMESTAMPTZ  DEFAULT NOW(),
    last_active TIMESTAMPTZ  DEFAULT NOW()
);
CREATE INDEX ON ca_chat_sessions (username);

CREATE TABLE ca_chat_messages (
    id                SERIAL       PRIMARY KEY,
    session_id        UUID         NOT NULL REFERENCES ca_chat_sessions(session_id) ON DELETE CASCADE,
    role              VARCHAR(20)  NOT NULL CHECK (role IN ('user', 'assistant')),
    encrypted_content TEXT         NOT NULL,
    key_version       VARCHAR(10)  NOT NULL DEFAULT 'v1',  -- version của key dùng để encrypt
    sources           JSONB,
    created_at        TIMESTAMPTZ  DEFAULT NOW()
);
CREATE INDEX ON ca_chat_messages (session_id, created_at DESC);
```

**Kiểm tra:** `\dt ca_chat*` trong psql - phải thấy 2 bảng.

---

## 2. Generate Encryption Key

Module dùng **key versioning** - mỗi key có version (v1, v2, ...). Message lưu kèm version
dùng để encrypt, cho phép rotate key mà không mất lịch sử cũ.

### Lần đầu triển khai

```bash
# Generate key v1
python -c "import os, base64; print(base64.b64encode(os.urandom(32)).decode())"
```

Ghi vào `.env` của **cả 2 bên** (Python service + C# client backend):

```env
CA_ENCRYPTION_KEY_V1=<output ở trên>
CA_ENCRYPTION_KEY_CURRENT=v1
```

**Quy tắc đặt tên:** `CA_ENCRYPTION_KEY_V<số>` - V phải viết hoa, số tăng dần (V1, V2, ...).

### Khi cần rotate key

```bash
# Generate key mới
python -c "import os, base64; print(base64.b64encode(os.urandom(32)).decode())"
```

Thêm vào `.env`, **không xoá key cũ**:

```env
CA_ENCRYPTION_KEY_V1=<key cũ - giữ nguyên để decrypt message cũ>
CA_ENCRYPTION_KEY_V2=<key mới>
CA_ENCRYPTION_KEY_CURRENT=v2
```

Deploy lại service. Message mới dùng v2; message cũ có `key_version='v1'` vẫn decrypt được bằng V1.

> **Không bao giờ xoá key cũ** khi còn message trong DB dùng version đó.

---

## 3. Xác nhận `qi_docs` có dữ liệu

```bash
# Kiểm tra collection tồn tại và có points
python -c "
from qdrant_client import QdrantClient
from shared.core.setting_common import QDRANT_URL, QDRANT_API_KEY
c = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
info = c.get_collection('qi_docs')
print('points:', info.points_count)
"
```

Nếu `points_count = 0` → chạy qdrant_ingestor trước để ingest tài liệu.

---

**Xong bước 0 → sang [02_config_retriever.md](02_config_retriever.md)**
