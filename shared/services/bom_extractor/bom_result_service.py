import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from shared.schemas.bom_extractor.bom_schemas import BomItem, BomScanPaths

logger = logging.getLogger(__name__)

# Thư mục lưu kết quả, tính từ root của my-servicey-service
_BASE_DIR = Path(__file__).resolve().parents[3] / "results" / "bom_extractor"
_COUNTER_FILE = _BASE_DIR / "counter.json"


def _ensure_base_dir() -> None:
    _BASE_DIR.mkdir(parents=True, exist_ok=True)


def get_next_id() -> int:
    """Đọc counter.json, tăng id, ghi lại. Tạo file nếu chưa có."""
    _ensure_base_dir()
    if _COUNTER_FILE.exists():
        with open(_COUNTER_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        next_id = data.get("current_id", 0) + 1
    else:
        next_id = 1

    with open(_COUNTER_FILE, "w", encoding="utf-8") as f:
        json.dump({"current_id": next_id}, f)

    logger.debug("Counter → scan_id=%d", next_id)
    return next_id


# ---------------------------------------------------------------------------
# Status management – theo dõi trạng thái background job
# ---------------------------------------------------------------------------

def save_status(scan_id: int, status: str, detail: str | None = None) -> None:
    """Lưu trạng thái job vào status.json."""
    scan_dir = _BASE_DIR / str(scan_id)
    scan_dir.mkdir(parents=True, exist_ok=True)
    data: Dict[str, Any] = {"status": status}
    if detail:
        data["detail"] = detail
    with open(scan_dir / "status.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


def load_status(scan_id: int) -> Dict[str, Any] | None:
    """Đọc status.json. Trả None nếu scan_id không tồn tại."""
    status_file = _BASE_DIR / str(scan_id) / "status.json"
    if not status_file.exists():
        return None
    with open(status_file, encoding="utf-8") as f:
        return json.load(f)


def save_response(scan_id: int, response_data: Dict[str, Any]) -> None:
    """Lưu response đầy đủ vào response.json để GET endpoint trả về."""
    scan_dir = _BASE_DIR / str(scan_id)
    with open(scan_dir / "response.json", "w", encoding="utf-8") as f:
        json.dump(response_data, f, ensure_ascii=False, indent=2)


def load_response(scan_id: int) -> Dict[str, Any] | None:
    """Đọc response.json. Trả None nếu chưa có."""
    resp_file = _BASE_DIR / str(scan_id) / "response.json"
    if not resp_file.exists():
        return None
    with open(resp_file, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Annotated image
# ---------------------------------------------------------------------------

def draw_annotated(img: np.ndarray, items: List[BomItem]) -> np.ndarray:
    """Vẽ bbox màu theo loại BOM lên ảnh, thêm label nhỏ phía trên."""
    annotated = img.copy()
    for item in items:
        pts = np.array(item.bbox, dtype=np.int32)
        color = tuple(item.color_bgr)  # BGR

        cv2.polylines(annotated, [pts], isClosed=True, color=color, thickness=2)

        label = item.type
        x, y = pts[0][0], pts[0][1] - 4
        cv2.putText(
            annotated, label, (x, max(y, 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA
        )

    return annotated


# ---------------------------------------------------------------------------
# Save scan results
# ---------------------------------------------------------------------------

def save_scan_result(
    scan_id: int,
    file_bytes: bytes,
    file_ext: str,                          # ".jpg" / ".png" / ".pdf"
    raw_results: List[Dict[str, Any]],
    classified_items: List[BomItem],
    annotated_imgs: List[np.ndarray],       # 1 phần tử với ảnh, N phần tử với PDF
) -> BomScanPaths:
    """
    Lưu toàn bộ kết quả của một lần scan vào thư mục results/bom_extractor/{scan_id}/.

    Returns:
        BomScanPaths với đường dẫn tương đối đến từng file.
    """
    scan_dir = _BASE_DIR / str(scan_id)
    scan_dir.mkdir(parents=True, exist_ok=True)
    logger.info("[scan %d] Lưu kết quả vào %s", scan_id, scan_dir)

    # 1. original (giữ đúng định dạng gốc)
    original_filename = f"original{file_ext}"
    original_path = scan_dir / original_filename
    with open(original_path, "wb") as f:
        f.write(file_bytes)
    logger.debug("[scan %d] Đã lưu %s", scan_id, original_filename)

    # 2. raw_text.json
    raw_path = scan_dir / "raw_text.json"
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(raw_results, f, ensure_ascii=False, indent=2)
    logger.debug("[scan %d] raw_text.json: %d entries", scan_id, len(raw_results))

    # 3. classified.json
    classified_path = scan_dir / "classified.json"
    classified_data = {
        "id": scan_id,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "total_classified": len(classified_items),
        "items": [item.model_dump() for item in classified_items],
    }
    with open(classified_path, "w", encoding="utf-8") as f:
        json.dump(classified_data, f, ensure_ascii=False, indent=2)
    logger.debug("[scan %d] classified.json: %d items", scan_id, len(classified_items))

    # 4. annotated images – lưu PNG (lossless) để giữ chất lượng
    annotated_paths: List[Path] = []
    for idx, ann_img in enumerate(annotated_imgs, start=1):
        ann_filename = "annotated.png" if len(annotated_imgs) == 1 else f"annotated_page_{idx}.png"
        ann_path = scan_dir / ann_filename
        cv2.imwrite(str(ann_path), ann_img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        annotated_paths.append(ann_path)
        logger.debug("[scan %d] Đã lưu %s (%d KB)", scan_id, ann_filename, ann_path.stat().st_size // 1024)

    # Đường dẫn tương đối từ root my-servicey-service
    _root = Path(__file__).resolve().parents[3]

    def rel(p: Path) -> str:
        try:
            return str(p.relative_to(_root)).replace("\\", "/")
        except ValueError:
            return str(p).replace("\\", "/")

    return BomScanPaths(
        original=rel(original_path),
        raw_text=rel(raw_path),
        classified=rel(classified_path),
        annotated_pages=[rel(p) for p in annotated_paths],
    )
