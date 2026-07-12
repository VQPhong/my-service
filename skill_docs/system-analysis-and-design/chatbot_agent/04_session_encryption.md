# Bước 3 - Session & Encryption

← [Quay lại tổng quan](../sys_analysis_chatbot_agent.md)

Tạo 2 file độc lập. Không phụ thuộc nhau - có thể làm song song nếu có 2 người.

---

## File 1: `shared/services/chatbot_agent/session_service.py`

```python
from __future__ import annotations
import uuid


def get_or_create_session(pg, username: str, session_id: str | None) -> dict:
    """Trả về session dict. Tạo mới nếu session_id=None hoặc không tìm thấy."""
    if session_id:
        row = _fetch_session(pg, session_id)
        if row:
            return row
    return _create_session(pg, username, session_id)


def _fetch_session(pg, session_id: str) -> dict | None:
    sql = "SELECT id, session_id, username FROM ca_chat_sessions WHERE session_id = %s"
    with pg.cursor() as cur:
        cur.execute(sql, (session_id,))
        row = cur.fetchone()
    if not row:
        return None
    return {"id": row[0], "session_id": str(row[1]), "username": row[2]}


def _create_session(pg, username: str, session_id: str | None) -> dict:
    sid = session_id or str(uuid.uuid4())
    sql = """
        INSERT INTO ca_chat_sessions (session_id, username)
        VALUES (%s, %s)
        ON CONFLICT (session_id) DO NOTHING
        RETURNING id, session_id, username
    """
    with pg.cursor() as cur:
        cur.execute(sql, (sid, username))
        row = cur.fetchone()
        pg.commit()
    return {"id": row[0], "session_id": str(row[1]), "username": row[2]}


def fetch_messages(pg, session_id: str, limit: int = 20) -> list[dict]:
    """Trả về list messages sắp xếp cũ → mới."""
    sql = """
        SELECT role, encrypted_content, key_version, sources, created_at
        FROM ca_chat_messages
        WHERE session_id = %s
        ORDER BY created_at DESC
        LIMIT %s
    """
    with pg.cursor() as cur:
        cur.execute(sql, (session_id, limit))
        rows = cur.fetchall()
    # Reverse để cũ → mới
    return [
        {
            "role": r[0], "encrypted_content": r[1],
            "key_version": r[2], "sources": r[3], "created_at": r[4],
        }
        for r in reversed(rows)
    ]


def insert_message(
    pg, session_id: str, role: str,
    encrypted_content: str, key_version: str,
    sources=None,
):
    sql = """
        INSERT INTO ca_chat_messages (session_id, role, encrypted_content, key_version, sources)
        VALUES (%s, %s, %s, %s, %s)
    """
    import json
    sources_json = json.dumps(sources) if sources else None
    with pg.cursor() as cur:
        cur.execute(sql, (session_id, role, encrypted_content, key_version, sources_json))
        pg.commit()


def update_session_last_active(pg, session_id: str):
    sql = "UPDATE ca_chat_sessions SET last_active = NOW() WHERE session_id = %s"
    with pg.cursor() as cur:
        cur.execute(sql, (session_id,))
        pg.commit()


def delete_session(pg, session_id: str) -> bool:
    sql = "DELETE FROM ca_chat_sessions WHERE session_id = %s RETURNING id"
    with pg.cursor() as cur:
        cur.execute(sql, (session_id,))
        deleted = cur.fetchone()
        pg.commit()
    return deleted is not None
```

---

## File 2: `shared/services/chatbot_agent/encryption.py`

**Thuật toán:** AES-256-GCM
**Key versioning:** mỗi key có version (v1, v2, ...), version lưu trong cột `key_version` của `ca_chat_messages`
**Format lưu DB:** `base64(iv[12] + ciphertext + auth_tag[16])`

```python
import os
import base64
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


def _load_keys() -> dict[str, bytes]:
    """Đọc tất cả CA_ENCRYPTION_KEY_V<n> từ env."""
    keys: dict[str, bytes] = {}
    for name, value in os.environ.items():
        if name.startswith("CA_ENCRYPTION_KEY_V"):
            version = name[len("CA_ENCRYPTION_KEY_"):].lower()  # "V1" → "v1"
            keys[version] = base64.b64decode(value)
    if not keys:
        raise RuntimeError("Không tìm thấy CA_ENCRYPTION_KEY_V<n> trong env")
    return keys


_KEYS            = _load_keys()
_CURRENT_VERSION = os.getenv("CA_ENCRYPTION_KEY_CURRENT", "v1").lower()


def encrypt(text: str) -> tuple[str, str]:
    """Trả về (encrypted_content, key_version)."""
    key = _KEYS[_CURRENT_VERSION]
    iv  = os.urandom(12)
    ct  = AESGCM(key).encrypt(iv, text.encode("utf-8"), None)
    return base64.b64encode(iv + ct).decode("ascii"), _CURRENT_VERSION


def decrypt(token: str, key_version: str) -> str:
    version = key_version.lower()
    if version not in _KEYS:
        raise KeyError(f"Key version '{version}' không tồn tại trong env")
    key    = _KEYS[version]
    data   = base64.b64decode(token)
    iv, ct = data[:12], data[12:]
    return AESGCM(key).decrypt(iv, ct, None).decode("utf-8")
```

**Cài thư viện:**
```bash
pip install cryptography
```

**C# client backend (giải mã cùng format):**

C# cần biết version để chọn đúng key. Truyền `key_version` kèm encrypted content hoặc lưu trong DB và gửi cùng response.

```csharp
// key lấy theo version, ví dụ: Configuration[$"CA_ENCRYPTION_KEY_{keyVersion.ToUpper()}"]
byte[] data  = Convert.FromBase64String(encryptedContent);
byte[] iv    = data[..12];
byte[] ct    = data[12..^16];
byte[] tag   = data[^16..];
byte[] key   = Convert.FromBase64String(keyForThisVersion);
byte[] plain = new byte[ct.Length];
using var aes = new AesGcm(key, 16);
aes.Decrypt(iv, ct, tag, plain);
string result = Encoding.UTF8.GetString(plain);
```

> Trong router, bọc `decrypt()` bằng try/except - nếu lỗi thì log warning và bỏ qua message đó, không crash session.

---

**Xong bước 3 → sang [05_router.md](05_router.md)**
