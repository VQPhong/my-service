"""
Tiện ích hình học zone dùng chung cho ppe_camera và zone_monitor_camera.

Functions:
    to_pixel_polygon - chuyển normalized polygon [0,1] -> pixel coords (numpy array).
    point_in_zone    - kiểm tra điểm (cx, cy) có nằm trong polygon zone không.
    shrink_polygon   - co polygon về phía tâm (centroid) theo hệ số factor.
"""

import cv2
import numpy as np


def to_pixel_polygon(
    zone_points: list[tuple[float, float]],
    frame_h: int,
    frame_w: int,
) -> np.ndarray:
    """
    Chuyển danh sách toạ độ normalized [0, 1] -> pixel coords dạng numpy array.

    Args:
        zone_points: list[(x_norm, y_norm)] - toạ độ đã chuẩn hoá theo kích thước frame.
        frame_h:     Chiều cao frame (pixel).
        frame_w:     Chiều rộng frame (pixel).

    Returns:
        np.ndarray shape (N, 2), dtype float32, đơn vị pixel.
    """
    return np.array(
        [[int(pt[0] * frame_w), int(pt[1] * frame_h)] for pt in zone_points],
        dtype=np.float32,
    )


def point_in_zone(
    cx: float,
    cy: float,
    pixel_polygon: np.ndarray,
) -> bool:
    """
    Kiểm tra điểm (cx, cy) có nằm bên trong polygon zone không (kể cả biên).

    Args:
        cx, cy:        Toạ độ trung tâm (pixel).
        pixel_polygon: np.ndarray shape (N, 2) - kết quả của to_pixel_polygon().

    Returns:
        True nếu điểm nằm trong hoặc trên biên polygon.
    """
    return cv2.pointPolygonTest(pixel_polygon, (float(cx), float(cy)), measureDist=False) >= 0


def shrink_polygon(
    polygon: list[tuple[float, float]],
    factor: float = 0.7,
) -> list[tuple[float, float]]:
    """
    Co polygon về phía centroid theo hệ số factor.

    Mỗi đỉnh được dịch chuyển: new_v = centroid + (v - centroid) * factor.
    Ví dụ factor = 0.7 -> vùng trong chiếm 70%, rìa ngoài 30% bị loại bỏ.

    Args:
        polygon: list[(x_norm, y_norm)] - toạ độ normalized [0, 1].
        factor:  Hệ số co (0 < factor <= 1). Mặc định 0.7.

    Returns:
        Polygon mới cùng định dạng với polygon đầu vào, đã được co lại.
    """
    if not polygon:
        return polygon
    cx = sum(pt[0] for pt in polygon) / len(polygon)
    cy = sum(pt[1] for pt in polygon) / len(polygon)
    return [
        (cx + (pt[0] - cx) * factor, cy + (pt[1] - cy) * factor)
        for pt in polygon
    ]
