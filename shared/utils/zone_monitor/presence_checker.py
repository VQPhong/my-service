import numpy as np

from shared.utils.detector.zone_geom_utils import point_in_zone, to_pixel_polygon

_PERSON_CLASS = 0  # COCO class 0 = person


def check_presence_in_zones(frame: np.ndarray, zones_info: list[dict], model) -> dict[str, bool]:
    """
    Chạy YOLO detect người trên một frame, trả về {zone_id: is_present}.

    zones_info: list[{"zone_id": str, "points": [(x_norm, y_norm), ...]}]

    Với mỗi zone: nếu trung tâm (center) của ít nhất một người nằm bên trong
    polygon zone (cv2.pointPolygonTest >= 0), zone được coi là có người.
    Sử dụng point-in-polygon thay vì bounding box để chính xác với zone đa giác.
    """
    h, w = frame.shape[:2]
    presence: dict[str, bool] = {z["zone_id"]: False for z in zones_info}

    if model is None:
        return presence

    results = model.predict(frame, classes=[_PERSON_CLASS], verbose=False)
    if not results or results[0].boxes is None:
        return presence

    boxes = results[0].boxes.xyxy.cpu().numpy()  # (N, 4) - pixel xyxy
    if len(boxes) == 0:
        return presence

    for zone in zones_info:
        zone_poly = to_pixel_polygon(zone["points"], h, w)
        for box in boxes:
            x1, y1, x2, y2 = box
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if point_in_zone(cx, cy, zone_poly):
                presence[zone["zone_id"]] = True
                break  # zone đã có người, không cần check tiếp

    return presence
