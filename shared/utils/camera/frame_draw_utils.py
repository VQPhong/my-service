"""
Tiện ích vẽ / xuất frame dùng chung cho ppe_camera và zone_monitor_camera.

Functions:
    draw_timestamp  - vẽ chuỗi timestamp lên frame với tuỳ chọn vị trí và nền.
    open_video_writer - tạo cv2.VideoWriter mp4v chuẩn.
"""

import cv2
import numpy as np


def draw_timestamp(
    frame: np.ndarray,
    ts_text: str,
    *,
    position: str | tuple[int, int] = "bottom-right",
    color: tuple[int, int, int] = (255, 255, 255),
    font_scale: float = 0.6,
    thickness: int = 2,
    with_background: bool = True,
) -> np.ndarray:
    """
    Vẽ chuỗi timestamp lên frame.

    Args:
        frame:           Frame BGR cần vẽ (sửa in-place, trả về cùng frame).
        ts_text:         Chuỗi cần hiển thị (vd. "2026-03-19 09:00:00").
        position:        "bottom-right" | "top-left" | (x, y) pixel.
        color:           Màu chữ dạng BGR.
        font_scale:      Kích thước font.
        thickness:       Độ dày nét.
        with_background: Nếu True, vẽ hình chữ nhật đen phía sau chữ.

    Returns:
        Frame đã vẽ (in-place, cùng object với đầu vào).
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(ts_text, font, font_scale, thickness)

    h, w = frame.shape[:2]
    if position == "bottom-right":
        x = w - tw - 10
        y = h - 10
    elif position == "top-left":
        x, y = 10, th + 10
    else:
        x, y = int(position[0]), int(position[1])

    if with_background:
        cv2.rectangle(frame, (x - 6, y - th - 6), (x + tw + 6, y + 4), (0, 0, 0), -1)

    cv2.putText(frame, ts_text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)
    return frame


def open_video_writer(
    path: str,
    fps: int | float,
    frame_hw: tuple[int, int],
) -> cv2.VideoWriter:
    """
    Tạo cv2.VideoWriter mp4v.

    Args:
        path:     Đường dẫn file mp4 đầu ra.
        fps:      Frames per second.
        frame_hw: (height, width) của frame.

    Returns:
        cv2.VideoWriter đã được khởi tạo.
    """
    h, w   = frame_hw
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(path, fourcc, fps, (w, h))
