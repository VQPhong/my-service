def format_detections(raw_data, src_size=(640, 640), dst_size=(1920, 1080)):
    """
    Convert raw detections into JSON format.
    Rescales bounding boxes and rounds confidence values by X after dot.
    """
    formatted = []
    for d in raw_data:
        bbox_rescaled = rescale_bbox(d.get("bbox", [0, 0, 0, 0]), src_size, dst_size)
        formatted.append({
            "class_id": d.get("class_id"),
            "class_name": d.get("class_name", "unknown"),
            "confidence": round(d.get("confidence", 0.0), 3),
            "bbox": bbox_rescaled
        })

    return formatted


def rescale_bbox(bbox, src_size, dst_size):
    """
    Rescale a bounding box from resized (src_size) to the original frame size (dst_size).
    Keeps coordinates consistent when the frame is resized for detection.
    """
    x1, y1, x2, y2 = bbox
    sw, sh = src_size
    dw, dh = dst_size
    scale_x = dw / sw
    scale_y = dh / sh
    return [
        int(x1 * scale_x),
        int(y1 * scale_y),
        int(x2 * scale_x),
        int(y2 * scale_y)
    ]


def expand_bbox(bbox, resize_scale, scale=0.1):
    """
    Expand input bbox by a given scale
    """
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1

    expand_x = width * scale / 2
    expand_y = height * scale / 2

    new_x1 = max(0, x1 - expand_x)
    new_y1 = max(0, y1 - expand_y)
    new_x2 = min(resize_scale[0], x2 + expand_x)
    new_y2 = min(resize_scale[1], y2 + expand_y)

    return [new_x1, new_y1, new_x2, new_y2]



def hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    """
    Convert hex color (#RRGGBB) to OpenCV BGR tuple
    """
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return (b, g, r)



def rescale_detections(detections, src_size, dst_size):
    resized = []

    for det in detections:
        det = det.copy()
        det["bbox"] = rescale_bbox(det["bbox"], src_size, dst_size)
        resized.append(det)

    return resized