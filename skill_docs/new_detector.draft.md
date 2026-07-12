# [NHÁP] Skill: /new-detector

> **Trạng thái:** Nháp - cần kiểm chứng thêm trước khi dùng chính thức.
> Khi ổn định: rename bỏ `.draft`, chuyển vào `new_module/detector.md`.

Thêm loại AI detector mới vào pipeline `$ARGUMENTS` (format: `<detector_name> <mô tả>`).

Ví dụ: `/new-detector FireDetector phát hiện lửa và khói`

---

## Kiến trúc detector trong project

```
shared/interface/detector/base_detector_interface.py   <- Abstract base (KHÔNG sửa)
        ↑ implements
shared/services/detector/base_detect_services.py       <- PPEDetector, PersonDetector (thêm class mới vào đây)
        ↑ wraps
shared/services/detector/detector_service.py           <- Hàm inference thực tế (YOLO calls)
        ↑ uses
shared/utils/detector/                                 <- Các utilities: bbox, zone, yolo model cache
```

---

## Bước 1 - Thêm hàm inference vào detector_service.py

Đọc `shared/services/detector/detector_service.py` để hiểu pattern hiện có.

Thêm hàm inference mới:

```python
async def <detector_name>_detection(
    frame: np.ndarray,
    original_width: int,
    original_height: int,
) -> List[Dict]:
    """Single-frame inference cho <detector_name>."""
    # TODO: gọi YOLO model tương ứng
    ...

async def <detector_name>_detection_batch(
    frames: List[np.ndarray],
    original_width: int,
    original_height: int,
) -> List[List[Dict]]:
    """Batch inference cho <detector_name>."""
    ...
```

---

## Bước 2 - Tạo concrete class trong base_detect_services.py

Trong `shared/services/detector/base_detect_services.py`, thêm:

```python
class <DetectorName>Detector(BaseDetector):
    """<Mô tả ngắn>."""

    async def detect(
        self,
        frame: np.ndarray,
        original_width: int,
        original_height: int,
    ) -> List[Dict]:
        return await <detector_name>_detection(frame, original_width, original_height)

    async def detect_batch(
        self,
        frames: List[np.ndarray],
        original_width: int,
        original_height: int,
    ) -> List[List[Dict]]:
        return await <detector_name>_detection_batch(frames, original_width, original_height)
```

---

## Bước 3 - Inject vào module

Trong `app_modules/<module_name>/main.py`:

```python
from shared.services.detector.base_detect_services import <DetectorName>Detector

detection_manager = DetectionManager(
    camera_ids=[...],
    detector=<DetectorName>Detector(),   # <- thay detector ở đây
)
```

---

## Format chuẩn detection result (List[Dict])

Mỗi detection trả về dict theo format:
```python
{
    "label": str,          # tên class (vd: "fire", "smoke")
    "confidence": float,   # 0.0 - 1.0
    "bbox": [x1, y1, x2, y2],  # tọa độ full-res pixels
}
```

Xem `shared/utils/detector/bbox_handling_utils.py` để biết các transform helper.

---

## TODO trước khi finalize skill này

- [ ] Xác nhận format dict detection từ `detector_service.py` - có trường nào khác `label/confidence/bbox` không?
- [ ] Xác nhận cách load YOLO model: dùng `shared/utils/detector/yolo_models_utils.py` hay load trực tiếp?
- [ ] Kiểm tra model TTL cache (`MODEL_TTL` trong `shared/core/setting.py`) có áp dụng cho detector mới không?
