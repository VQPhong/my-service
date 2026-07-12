import cv2
import numpy as np

from shared.schemas.object_detection.object_detection_models import (
    DetectResponse,
    DetectedObject,
)
from shared.utils.detector.detector_utils import detect_object


def decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    np_arr = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    return frame


def run_detection(
    image_bytes: bytes,
    model_key: str,
    conf: float = 0.25,
    iou: float = 0.45,
) -> DetectResponse:
    frame = decode_image_bytes(image_bytes)
    if frame is None:
        return DetectResponse(model_key=model_key, count=0, objects=[])

    raw = detect_object(model_key, frame, conf=conf, iou=iou)

    objects = [
        DetectedObject(
            class_id=det["class_id"],
            class_name=det["class_name"],
            confidence=round(float(det["confidence"]), 3),
            bbox=[int(v) for v in det["bbox"]],
        )
        for det in raw
    ]

    return DetectResponse(
        model_key=model_key,
        count=len(objects),
        objects=objects,
    )
