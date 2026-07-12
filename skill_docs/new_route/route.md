# Skill: /new-route

Thêm API endpoint mới vào module `$ARGUMENTS` (format: `<module_name> <mô tả ngắn>`).

Ví dụ: `/new-route zone_monitor lấy thống kê vắng mặt theo ngày`

---

## Hướng dẫn thực hiện

Đọc các file hiện có trong module để hiểu pattern trước khi tạo mới. Cụ thể:
- `app_modules/<module_name>/main.py` - cách register router
- `shared/routers/<module_name>/` - các router hiện có
- `shared/schemas/<module_name>/` - các schema hiện có

---

## Kiến trúc 3 lớp bắt buộc

```
shared/schemas/<module_name>/<module_name>_models.py   <- Pydantic models
shared/routers/<module_name>/<feature>_routes.py       <- APIRouter + endpoint logic
app_modules/<module_name>/main.py                      <- app.include_router(...)
```

Tùy chọn thêm nếu logic phức tạp:
```
shared/services/<module_name>/<feature>_service.py     <- Business logic tách riêng
```

---

## Bước 1 - Xác định schema

Trong `shared/schemas/<module_name>/<module_name>_models.py`, thêm (hoặc tạo file mới nếu chưa có):

```python
from pydantic import BaseModel
from typing import Optional

class <Feature>Request(BaseModel):
    # request body fields

class <Feature>Response(BaseModel):
    # response fields
```

Nếu file schema đã tồn tại, thêm vào cuối, không tạo file mới.

---

## Bước 2 - Tạo router

Tạo hoặc thêm vào `shared/routers/<module_name>/<feature>_routes.py`:

```python
from fastapi import APIRouter, Query
from shared.schemas.<module_name>.<module_name>_models import <Feature>Request, <Feature>Response

router = APIRouter(prefix="/<module_prefix>", tags=["<module_tag>"])

@router.get("/<endpoint_path>", response_model=<Feature>Response)
def <function_name>(...):
    """Mô tả endpoint."""
    ...
```

Quy tắc:
- `prefix` nhất quán với các router cùng module
- Dùng `response_model=` cho mọi endpoint
- DB access trực tiếp trong router chỉ khi logic đơn giản; nếu phức tạp → tách ra `services/`

---

## Bước 3 - Đăng ký router

Trong `app_modules/<module_name>/main.py`, thêm:

```python
from shared.routers.<module_name>.<feature>_routes import router as <feature>_router
# ...
app.include_router(<feature>_router)
```

---

## Bước 4 - Cập nhật README

Thêm endpoint mới vào bảng **API Endpoints** trong `app_modules/<module_name>/README.md`:

```markdown
| `METHOD` | `/path` | Mô tả ngắn |
```

---

## Lưu ý

- Không tạo file schema riêng nếu chỉ có 1-2 model đơn giản - thêm vào file schema hiện có
- Không tạo service layer nếu logic chỉ là 1 query DB đơn giản
- Kiểm tra prefix của các router cùng module để tránh conflict
- Nếu endpoint cần tham số runtime (port, connection string, model path, v.v.) → đọc `app_modules/<module_name>/README.md` để xác định nguồn cấu hình. Nếu README chưa có thông tin đó → hỏi user trước khi hardcode bất kỳ giá trị nào.
