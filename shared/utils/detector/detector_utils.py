"""
Main business logic
"""

import time

from shared.schemas.pcb_analyzer.pcb_analyzer_models import DetectionDto
from shared.utils.detector.yolo_models_utils import get_model
from typing import List


def detect_object(
    key,
    frame,
    conf=0.25,
    iou=0.45
):
    model = get_model(key)

    results = model.predict(source=frame, conf=conf, iou=iou, verbose=False)
    return _parse_results(results, model)


def detect_object_xyxy(
    key,
    frame,
    conf: float = 0.05,
    iou: float = 0.45
) -> List[DetectionDto]:
    """
    Detector adapter.

    Returns:
        List[DetectionDto]
        - absolute pixel coordinates (x1, y1, x2, y2)
    """

    model = get_model(key)

    results = model.predict(
        source=frame,
        conf=conf,
        iou=iou,
        verbose=False
    )

    detections: List[DetectionDto] = []

    if not results or results[0].boxes is None:
        return detections

    for box in results[0].boxes:
        try:
            # ---- extract raw values ----
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            confidence = box.conf[0].item()
            class_id = box.cls[0].item()

            print("confidence: ", confidence)
            print("class_id: ", class_id)
            print("X1 ", x1)
            print("Y1 ", y1)
            print("X2 ", x2)
            print("Y2 ", y2)


            if x2 <= x1 or y2 <= y1:
                continue

            print("class_id", class_id)
            detections.append(
                DetectionDto(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    confidence=confidence,
                    class_id=str(class_id)
                )
            )

        except Exception as e:
            # do not silently swallow errors during development
            print("Detection mapping error:", e)

    return detections


def detect_object_specific_class(key, frame, conf=0.4, iou=0.45, class_id=0):
    model = get_model(key)

    classes_filter = None
    if class_id is not None:
        if class_id in model.names:
            classes_filter = [class_id]
        else:
            # If class does not exist, return empty result
            return []

    results = model.predict(
        source=frame,
        conf=conf,
        iou=iou,
        classes=classes_filter,
        verbose=False
    )
    return _parse_results(results, model)


def _parse_results_single(result, model) -> list:
    """Parse detections from one YOLO Results object."""
    detections = []
    if result.boxes is None:
        return detections
    for box in result.boxes:
        try:
            cls_id = int(box.cls[0])
            detections.append({
                "class_id":   cls_id,
                "class_name": model.names[cls_id],
                "confidence": float(box.conf[0]),
                "bbox":       box.xyxy[0].tolist(),
            })
        except Exception:
            pass
    return detections


def _parse_results(results, model) -> list:
    """Parse detections from model.predict() output for a single frame."""
    if not results:
        return []
    return _parse_results_single(results[0], model)


def detect_object_specific_class_batch(
    key: str,
    frames: list,
    conf: float = 0.4,
    iou: float = 0.45,
    class_id: int = 0,
) -> list:
    """
    Batch version of detect_object_specific_class.

    Args:
        key: model key passed to get_model().
        frames: list of np.ndarray images (same resolution recommended).
        conf, iou: detection thresholds.
        class_id: YOLO class index to filter; None means all classes.

    Returns:
        list[list[dict]] - one detection list per input frame.
    """
    model = get_model(key)
    if class_id is not None:
        if class_id not in model.names:
            return [[] for _ in frames]
        classes_filter = [class_id]
    else:
        classes_filter = None

    results = model.predict(
        source=frames,
        conf=conf,
        iou=iou,
        classes=classes_filter,
        verbose=False,
    )
    return [_parse_results_single(r, model) for r in results]


def detect_object_batch(
    key: str,
    frames: list,
    conf: float = 0.25,
    iou: float = 0.45,
) -> list:
    """
    Batch version of detect_object (all classes).

    Returns:
        list[list[dict]] - one detection list per input frame.
    """
    model = get_model(key)
    results = model.predict(source=frames, conf=conf, iou=iou, verbose=False)
    return [_parse_results_single(r, model) for r in results]


def detect_and_crop(tile, offset_x, offset_y, detector_key):
    detections = detect_object(detector_key, tile)

    crops = []
    w, h = tile.size

    for det in detections:
        # YOLO format assumed: cls, conf, x1, y1, x2, y2 (normalized)
        _, _, x1, y1, x2, y2 = det

        x1 = float(x1 * w)
        y1 = float(y1 * h)
        x2 = float(x2 * w)
        y2 = float(y2 * h)

        crop = tile.crop((x1, y1, x2, y2))
        crops.append(crop)

    return crops


def split_detections(detections: list):
    persons = []
    head = []
    hands = []
    masks = []

    for det in detections:
        name = det["class_name"]

        if name == "person":
            persons.append(det)
        elif name in {"head_hat", "head_bare", "face_bare"}:
            head.append(det)
        elif name in {"hand_bare", "hand_gloves"}:
            hands.append(det)
        elif name == "face_mask":
            masks.append(det)

    return persons, head, hands, masks


def expand_bbox(bbox, img_size=None, ratio=0.2):
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1

    dx = w * ratio
    dy = h * ratio

    return x1 - dx, y1 - dy, x2 + dx, y2 + dy