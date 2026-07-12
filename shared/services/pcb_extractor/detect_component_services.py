import cv2
from typing import List
from shared.core.setting import IOU_THRESHOLD
from shared.schemas.pcb_extractor.pcb_extractor_models import TileMeta, TileDetection, FinalDetection


def compute_iou(a, b):
    ax1, ay1, ax2, ay2 = _normalize_bbox(a)
    bx1, by1, bx2, by2 = _normalize_bbox(b)

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0



def _normalize_bbox(b):
    """
    Normalize bbox to (x1, y1, x2, y2) as floats.
    Accepts:
      - list/tuple [x1, y1, x2, y2]
      - dict {"x1":..,"y1":..,"x2":..,"y2":..}
    """
    if isinstance(b, (list, tuple)):
        if len(b) != 4:
            raise ValueError(f"Invalid bbox list length: {b}")
        x1, y1, x2, y2 = b
    elif isinstance(b, dict):
        x1 = b.get("x1")
        y1 = b.get("y1")
        x2 = b.get("x2")
        y2 = b.get("y2")
    else:
        raise TypeError(f"Unsupported bbox type: {type(b)}")

    try:
        return (
            float(x1),
            float(y1),
            float(x2),
            float(y2),
        )
    except Exception as e:
        raise ValueError(f"Cannot cast bbox values to float: {b}") from e



def merge_and_draw(
    original_image_path: str,
    tiles_meta: List[TileMeta],
    detections: List[TileDetection],
    components: List[dict],
    output_image_path: str
) -> List[FinalDetection]:

    img = cv2.imread(original_image_path)
    if img is None:
        raise ValueError("Cannot load original image")

    component_boxes = [c["bbox"] for c in components]
    tile_map = {t.image: t for t in tiles_meta}

    final_results: List[FinalDetection] = []
    idx = 0

    for det in detections:
        tile = tile_map.get(det.tile_image)
        if tile is None:
            continue

        ox, oy = tile.origin
        global_box = [
            det.bbox[0] + ox,
            det.bbox[1] + oy,
            det.bbox[2] + ox,
            det.bbox[3] + oy,
        ]

        best_iou = 0.0
        for cb in component_boxes:
            best_iou = max(best_iou, compute_iou(global_box, cb))

        if best_iou < IOU_THRESHOLD:
            continue

        idx += 1
        final_results.append(
            FinalDetection(
                id=idx,
                bbox=global_box,
                confidence=det.conf,
                iou_with_candidate=round(best_iou, 3),
            )
        )

        cv2.rectangle(
            img,
            (global_box[0], global_box[1]),
            (global_box[2], global_box[3]),
            (0, 0, 255),
            2,
        )

    cv2.imwrite(output_image_path, img)
    return final_results
