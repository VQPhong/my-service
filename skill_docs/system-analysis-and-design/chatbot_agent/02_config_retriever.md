# Bước 1 - Config & Retriever

← [Quay lại tổng quan](../sys_analysis_chatbot_agent.md)

Tạo 2 file. Không có logic nghiệp vụ ở bước này - chỉ config và abstraction layer.

---

## File 1: `app_modules/chatbot_agent/setting.py`

```python
import os

# Qdrant
COLLECTION        = os.getenv("CA_QDRANT_COLLECTION", "qi_docs")
TOP_K             = int(os.getenv("CA_TOP_K", "5"))
SCORE_THRESHOLD   = float(os.getenv("CA_SCORE_THRESHOLD", "0.5"))
MAX_CONTEXT_CHARS = int(os.getenv("CA_MAX_CONTEXT_CHARS", "6000"))

# Session
HISTORY_TURNS = int(os.getenv("CA_HISTORY_TURNS", "10"))  # số turn = cặp user+assistant

# Timeouts (giây)
GATEWAY_TIMEOUT = int(os.getenv("CA_GATEWAY_TIMEOUT", "30"))
QDRANT_TIMEOUT  = float(os.getenv("CA_QDRANT_TIMEOUT", "5.0"))
LLM_TIMEOUT     = int(os.getenv("CA_LLM_TIMEOUT", "60"))

# Gateway URL
GATEWAY_URL = os.getenv("CA_GATEWAY_URL", "http://localhost:8005")

# Permission whitelist - chỉ các giá trị này được phép dùng để filter Qdrant
ALLOWED_PERMISSIONS: frozenset[str] = frozenset(
    os.getenv("CA_ALLOWED_PERMISSIONS", "assembly,ism,internal").split(",")
)
```

> **Không được hardcode** các giá trị này ở bất kỳ chỗ nào khác. Luôn `from app_modules.chatbot_agent.setting import ...`

---

## File 2: `shared/services/chatbot_agent/retriever.py`

```python
from __future__ import annotations
from dataclasses import dataclass
from abc import ABC, abstractmethod

from qdrant_client.models import Filter, FieldCondition, MatchAny, MatchValue
from shared.repository.qdrant.base import search   # reuse - không viết lại


@dataclass
class DocumentChunk:
    file_name: str
    heading:   str    # "h1 > h2 > h3" joined, bỏ None
    content:   str
    score:     float


class Retriever(ABC):
    @abstractmethod
    def search(
        self,
        query_vector:     list[float],
        permissions:      list[str],
        file_name_filter: str | None = None,
    ) -> list[DocumentChunk]: ...


class QdrantRetriever(Retriever):
    def __init__(self, qdrant_client, collection: str, top_k: int, score_threshold: float):
        self._client     = qdrant_client
        self._collection = collection
        self._top_k      = top_k
        self._threshold  = score_threshold

    def search(self, query_vector, permissions, file_name_filter=None) -> list[DocumentChunk]:
        must = [FieldCondition(key="permission", match=MatchAny(any=permissions))]
        if file_name_filter:
            must.append(FieldCondition(key="file_name", match=MatchValue(value=file_name_filter)))

        points = search(
            self._client, self._collection,
            vector=query_vector,
            limit=self._top_k,
            score_threshold=self._threshold,
            query_filter=Filter(must=must),
        )
        return [self._to_chunk(p) for p in points]

    @staticmethod
    def _to_chunk(point) -> DocumentChunk:
        p = point.payload
        heading = " > ".join(h for h in [p.get("h1"), p.get("h2"), p.get("h3")] if h)
        return DocumentChunk(
            file_name=p.get("file_name", ""),
            heading=heading,
            content=p.get("page_content", ""),
            score=point.score,
        )
```

**Lưu ý:**
- `search()` import từ `shared/repository/qdrant/base.py` - **không viết lại**.
- `permission` trong `qi_docs` là `str` (single). `MatchAny` vẫn hoạt động đúng.
- Agent sẽ chỉ gọi `retriever.search()` - không bao giờ import `QdrantRetriever` hay `qdrant_client` trực tiếp trong agent.

---

**Xong bước 1 → sang [03_agent.md](03_agent.md)**
