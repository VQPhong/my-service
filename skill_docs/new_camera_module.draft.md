# Skill: /new-camera-module

Tạo module camera giám sát mới `$ARGUMENTS` (format: `<module_name> <ftype> <port>`).

Ví dụ: `/new-camera-module activity_monitor 3 8006`

---

## Xác nhận trước khi bắt đầu (BẮT BUỘC hỏi nếu chưa rõ)

Nếu các thông tin dưới đây chưa được cung cấp trong arguments, **hỏi user trước khi viết bất kỳ dòng code nào**:

**1. `ftype` đã tồn tại trong SSMS chưa?**

Bảng `production.dbo.CV_Camera` dùng `FType` để lọc camera. FType hiện có:
- `1` → ppe_camera, region_monitor_camera
- `2` → zone_monitor_camera

Nếu module mới cần FType riêng (vd: `ftype=3`) → xác nhận user đã tạo FType đó trong SSMS, hoặc tái sử dụng FType phù hợp. **Không tự đặt giá trị ftype nếu chưa xác nhận.**

**2. Module có cần lưu session (ảnh + video + metadata)?**
- Có → dùng `DetectionManager` + `FrameSaver` (như `ppe_camera`)
- Không → dùng manager nhẹ hơn, chỉ ghi sự kiện state-change (như `zone_monitor_camera`)

**3. Cần loại AI nào?**
- Detect PPE (mũ, găng, khẩu trang) → `PPEDetector`
- Chỉ detect người → `PersonDetector`
- Loại mới → cần thêm `/new-detector` trước

---

## Pattern A - Module nhẹ (state-change only, như zone_monitor)

### Cấu trúc files cần tạo

```
app_modules/<module_name>/
├── __init__.py
├── main.py
├── Dockerfile
├── docker-compose.yaml
├── docker-compose-product.dev.yaml
├── requirements.txt
└── README.md

shared/manager/<module_domain>/
└── <module_name>_manager.py      <- Manager class chính

shared/routers/<module_name>/
├── __init__.py
├── camera_routes.py              <- ping / status endpoints
└── event_routes.py               <- query endpoints

shared/schemas/<module_name>/
├── __init__.py
└── <module_name>_models.py
```

### Template main.py (Pattern A)

```python
import asyncio
from fastapi import FastAPI
from shared.db.sqlite.<module>_conn import ensure_db
from shared.manager.camera.camera_scheduler_manager import CameraScheduler
from shared.manager.<domain>.<module_name>_manager import <ModuleName>Manager
from shared.repository.ssms.camera_repo import camera_repository
from shared.routers.super_common import router as common_router
# import routers...

app = FastAPI()
app.include_router(common_router)
# app.include_router(...)

zone_managers: list[<ModuleName>Manager] = []

@app.on_event("startup")
async def startup():
    global zone_managers
    ensure_db()

    cameras_cfg = camera_repository.get_cameras(ftype=<ftype>)
    for cfg in cameras_cfg:
        cam_id    = cfg["camera_id"]
        zones     = camera_repository.get_zone_configs(cam_id)
        schedules = camera_repository.get_schedules(cam_id)
        scheduler = CameraScheduler(schedules) if schedules else None

        manager = <ModuleName>Manager(
            camera_id=cam_id,
            video_path=cfg["video_path"],
            zones_info=zones,
            scheduler=scheduler,
        )
        zone_managers.append(manager)
        asyncio.create_task(manager.start())

@app.on_event("shutdown")
def shutdown():
    for m in zone_managers:
        m.stop()
```

---

## Pattern B - Module đầy đủ với session (như ppe_camera)

### Template main.py (Pattern B)

```python
import asyncio
from fastapi import FastAPI
from shared.manager.camera.camera_scheduler_manager import CameraScheduler
from shared.manager.camera.camera_manager import CameraManager
from shared.manager.detection.detection_manager import DetectionManager
from shared.repository.ssms.camera_repo import camera_repository
from shared.core.shared_state import shared_state_registry
from shared.routers.detector.control_routes import bind_scheduler
from shared.services.detector.base_detect_services import <DetectorClass>
# import routers...

app = FastAPI()
# app.include_router(...)

_schedulers: dict[str, CameraScheduler] = {}
app.include_router(bind_scheduler(_schedulers))

camera_managers: list[CameraManager] = []
detection_manager: DetectionManager | None = None

@app.on_event("startup")
async def startup():
    global camera_managers, detection_manager
    cameras = camera_repository.get_cameras(ftype=<ftype>)

    for cfg in cameras:
        cam_id = cfg["camera_id"]
        _schedulers[cam_id] = CameraScheduler(camera_repository.get_schedules(cam_id))
        zones = camera_repository.get_zones(cam_id)
        if zones:
            shared_state_registry.get(cam_id).zone_polygons = zones

    camera_managers = [
        CameraManager(camera_id=cfg["camera_id"], video_path=cfg["video_path"],
                      scheduler=_schedulers[cfg["camera_id"]])
        for cfg in cameras
    ]
    detection_manager = DetectionManager(
        camera_ids=[cfg["camera_id"] for cfg in cameras],
        detector=<DetectorClass>(),
    )
    for cam in camera_managers:
        asyncio.create_task(cam.start())
    asyncio.create_task(detection_manager.start())

@app.on_event("shutdown")
def shutdown():
    for cam in camera_managers:
        cam.stop()
    if detection_manager:
        detection_manager.stop()
```

---

## Ghi chú kỹ thuật

### `ftype` mapping trong CV_Camera (SSMS)

`ftype` là cột `FType` trong bảng `production.dbo.CV_Camera`, dùng để phân loại camera theo loại module:

| FType | Module sử dụng |
|-------|---------------|
| `1` | `ppe_camera`, `region_monitor_camera` (region-based detection) |
| `2` | `zone_monitor_camera` (zone absence detection) |

Module mới cần FType riêng - cần tạo FType mới trong SSMS hoặc tái sử dụng FType phù hợp.

### `get_zone_configs()` vs `get_zones()`

| Method | Return type | Dùng khi |
|--------|-------------|----------|
| `get_zones(cam_id)` | `list[list[tuple]]` - raw polygon points | Cần gán vào `shared_state_registry.zone_polygons` (Pattern B) |
| `get_zone_configs(cam_id)` | `list[dict]` - có cả `zone_id` + points | Manager cần metadata zone để ghi event (Pattern A) |

### SQLite connection pattern (nếu module cần local DB)

Tham khảo `shared/db/sqlite/zone_monitor_conn.py`:

1. Tạo `shared/db/sqlite/<module>_conn.py` với `ensure_db()` + `get_connection()`
2. DB tự động tạo tại `localdb/sqlite/<module>.db` khi gọi `ensure_db()` lúc startup
3. Gọi `ensure_db()` trong `@app.on_event("startup")` trước mọi thao tác DB

> Tham số cấu hình (thresholds, intervals, env vars) không ghi vào skill - định nghĩa trong README.md của module.
