import base64
import json
import logging
import re
import time
from typing import List, Tuple

import cv2
# OCR via pluggable _readtext() backend - PaddleOCR only (EasyOCR fully removed)
import httpx
import numpy as np

from app.core.hmac_utils import sign_payload

from shared.schemas.bom_extractor.bom_schemas import BomItem, BomScanResponse
from shared.services.bom_extractor.bom_classifier import classify_texts
from shared.services.bom_extractor.bom_result_service import (
    _BASE_DIR,
    draw_annotated,
    save_scan_result,
    save_status,
    save_response,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Zone masking - paint white over areas outside include zones / inside exclude zones
# ---------------------------------------------------------------------------

# Frontend renders PDF at scale=4.0 (288 DPI). Python renders at 600 DPI.
# Zone coords are in frontend space. Must convert to Python pixel space.
_FRONTEND_SCALE = 4.0
_PDF_BASE_DPI = 72.0
_PYTHON_DPI = 600.0
_CANVAS_TO_PYTHON = (_PYTHON_DPI / _PDF_BASE_DPI) / _FRONTEND_SCALE  # 8.333/4 = 2.083


def _parse_zones(zones_json: str | None) -> list[dict]:
    """Parse zones JSON string from frontend."""
    if not zones_json:
        return []
    try:
        return json.loads(zones_json)
    except (json.JSONDecodeError, TypeError):
        return []


def _build_zone_mask(img_shape: tuple, zones: list[dict], page: int, is_pdf: bool = True) -> np.ndarray | None:
    """
    Build binary mask from zone definitions: 255 = keep (OCR this area), 0 = skip.
    "Last wins" - zones are applied in ID order (ascending). Later zones override earlier.
    Supports rect zones and freehand (brush) zones.

    For PDF: zones in frontend canvas space (PDF.js scale=4.0), convert to Python 600 DPI.
    For images: zones in image pixel space, scale = 1.0.
    """
    page_zones = [z for z in zones if z.get("page") == page]
    if not page_zones:
        return None

    has_include = any(z.get("type") == "include" for z in page_zones)
    if not has_include:
        return None

    H, W = img_shape[:2]
    s = _CANVAS_TO_PYTHON if is_pdf else 1.0

    # Start with black mask (all excluded)
    mask = np.zeros((H, W), dtype=np.uint8)

    # Apply zones in ID order (ascending) - "last wins"
    sorted_zones = sorted(page_zones, key=lambda z: z.get("id", 0))

    for z in sorted_zones:
        val = 255 if z.get("type") == "include" else 0
        shape = z.get("shape", "rect")

        if shape == "freehand":
            # Brush stroke: draw thick polyline on mask
            pts = z.get("points", [])
            if len(pts) < 2:
                continue
            brush_w = max(1, int(z.get("brushWidth", 30) * s))
            np_pts = np.array([[int(p["x"] * s), int(p["y"] * s)] for p in pts], dtype=np.int32)
            cv2.polylines(mask, [np_pts], isClosed=False, color=int(val), thickness=brush_w)
        else:
            # Rectangle zone
            x0 = max(0, int(z["x"] * s))
            y0 = max(0, int(z["y"] * s))
            x1 = min(W, int((z["x"] + z["w"]) * s))
            y1 = min(H, int((z["y"] + z["h"]) * s))
            mask[y0:y1, x0:x1] = val

    kept_pct = np.count_nonzero(mask) / mask.size * 100
    logger.info("[zone_mask] Page %d: %.1f%% of image kept by zones (%d zones, last-wins)",
                page, kept_pct, len(sorted_zones))

    return mask


def _crop_to_zones(
    img: np.ndarray,
    zone_mask: np.ndarray,
    padding: int = 50,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Crop image + mask to bounding box of include zones + padding.

    Reduces image size before preprocessing/tiling → fewer tiles, less memory.
    All OCR bbox coordinates need (x_offset, y_offset) added to map back to original.

    Returns: (cropped_img, cropped_mask, x_offset, y_offset)
    """
    ys, xs = np.where(zone_mask > 0)
    if len(ys) == 0:
        return img, zone_mask, 0, 0  # no include area → keep original

    H, W = img.shape[:2]
    y0 = max(0, int(ys.min()) - padding)
    y1 = min(H, int(ys.max()) + padding)
    x0 = max(0, int(xs.min()) - padding)
    x1 = min(W, int(xs.max()) + padding)

    cropped_img = img[y0:y1, x0:x1].copy()
    cropped_mask = zone_mask[y0:y1, x0:x1].copy()

    return cropped_img, cropped_mask, x0, y0


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TILE_SIZE = 1280        # kích thước mỗi tile (pixel)
TILE_OVERLAP = 320      # overlap giữa các tile liền kề (tăng từ 200 → 320 để text dài không bị cắt)
TILE_THRESHOLD = 1600   # nếu max(H, W) > ngưỡng này thì dùng tiling
DEDUP_IOU_THRESHOLD = 0.3
CONTAINMENT_AREA_THRESHOLD = 0.70   # >70% area of A inside B → A is contained
MULTILINE_HEIGHT_FACTOR = 1.5       # bbox height > text_height * 1.5 → potential multi-line
PROJECTION_VALLEY_RATIO = 0.2       # row < 20% of peak → valid split point
MIN_CONFIDENCE = 0.2                # absolute confidence floor - below = noise

# Upscale ảnh nhỏ cho OCR đọc tốt hơn (áp dụng khi DPI thấp)
MIN_SHORT_SIDE = 1200   # nếu cạnh ngắn nhỏ hơn ngưỡng này thì upscale

# Merge fragments: khoảng cách x tối đa (tính theo % chiều cao bbox)
MERGE_X_GAP_RATIO = 1.5     # gap < 1.5 lần chiều cao → merge
MERGE_Y_OVERLAP_RATIO = 0.5 # phải chồng >= 50% theo trục y

# ---------------------------------------------------------------------------
# OCR backend - PaddleOCR only (set via set_ocr_backend at app startup)
# ---------------------------------------------------------------------------
_ocr_readtext_fn = None


def set_ocr_backend(fn):
    """Set the OCR backend function. Must be called at app startup."""
    global _ocr_readtext_fn
    _ocr_readtext_fn = fn


def _readtext(image: np.ndarray) -> list:
    """Run OCR on image via PaddleOCR backend."""
    if _ocr_readtext_fn is None:
        raise RuntimeError(
            "OCR backend not set. Call set_ocr_backend() in app startup. "
            "EasyOCR has been fully removed from this project."
        )
    return _ocr_readtext_fn(image)


# ---------------------------------------------------------------------------
# Wire detection – Line-aware OCR (adaptive)
# ---------------------------------------------------------------------------
WIRE_CANNY_LOW = 30
WIRE_CANNY_HIGH = 120
WIRE_HOUGH_THRESHOLD = 60
WIRE_MAX_GAP = 10                   # px – tolerance cho đường bị đứt nhẹ
WIRE_ANGLE_TOL = 5                  # degree – chỉ detect gần ngang/dọc
WIRE_MASK_THICKNESS = 3             # px – độ dày mask vẽ lên wire
WIRE_SEGMENT_GAP = 5                # px – gap >= này trên edge image → cắt line

# Adaptive threshold dựa trên text size thực tế
WIRE_TEXT_HEIGHT_MULTIPLIER = 1.5   # minLineLength = text_height × multiplier (was 2)
WIRE_MIN_LINE_LENGTH_FLOOR = 30    # sàn tuyệt đối cho minLineLength (was 50)
WIRE_MIN_COMPONENTS = 10            # tối thiểu components để tin text height
WIRE_FALLBACK_MIN_LENGTH = 100     # fallback khi không đủ text
WIRE_TEXT_ZONE_DILATION_FACTOR = 0.15  # dilation = text_height × factor (pixel-level mask, nhỏ hơn bbox)


def _estimate_text_height(
    gray: np.ndarray,
    img_bgr: np.ndarray | None = None,
) -> Tuple[int, np.ndarray]:
    """
    Ước lượng chiều cao text phổ biến + xây text zone mask.
    Dùng Otsu threshold → tìm components dạng text (lọc noise, border, wire)
    → trả (p75 chiều cao, binary mask vùng text đã dilate).

    Nếu có ảnh BGR, loại pixel đỏ (wire) khỏi binary trước khi tính components.
    Trong bản vẽ kỹ thuật, đỏ và xanh lá có grayscale gần trùng (~76),
    khiến wire bị gộp với text trong connected component analysis.
    """
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Loại pixel đỏ (wire) khỏi binary → ngăn wire gộp với text
    if img_bgr is not None:
        b, g, r = cv2.split(img_bgr)
        # Red-dominant: R vượt trội so với G và B (wire đỏ trên nền sáng)
        red_dominant = (r.astype(np.int16) - g.astype(np.int16) > 50) & (r > 100)
        binary[red_dominant] = 0

    n_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    img_h, img_w = gray.shape[:2]
    img_area = img_h * img_w
    max_component_h = img_h * 0.05

    heights = []
    text_label_ids = []
    for i in range(1, n_labels):  # skip background label 0
        x, y, w, h, area = stats[i]
        if area < 20 or area > img_area * 0.01:
            continue
        aspect = w / max(h, 1)
        if aspect > 10 or aspect < 0.1:
            continue
        if h > max_component_h:
            continue
        heights.append(h)
        text_label_ids.append(i)

    # Build text zone mask từ actual pixels (pixel-level, sát chữ hơn bbox)
    if text_label_ids:
        text_zone_mask = np.isin(_labels, text_label_ids).astype(np.uint8) * 255
    else:
        text_zone_mask = np.zeros(gray.shape[:2], dtype=np.uint8)

    if len(heights) < WIRE_MIN_COMPONENTS:
        fallback_h = WIRE_FALLBACK_MIN_LENGTH // WIRE_TEXT_HEIGHT_MULTIPLIER
        dilation = max(int(fallback_h * WIRE_TEXT_ZONE_DILATION_FACTOR), 2)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (dilation * 2 + 1, dilation * 2 + 1))
        text_zone_mask = cv2.dilate(text_zone_mask, kernel, iterations=1)
        return fallback_h, text_zone_mask

    p50 = int(np.percentile(heights, 50))
    p75 = int(np.percentile(heights, 75))
    # Clamp: tránh inflate bởi title block (font lớn). Dùng p50 làm anchor.
    text_height = min(p75, int(p50 * 1.3))
    text_height = max(text_height, 5)
    text_height = min(text_height, 40)  # hard cap - bản vẽ kỹ thuật hiếm khi > 40px

    # Dilate text zone proportional to text height
    dilation = max(int(text_height * WIRE_TEXT_ZONE_DILATION_FACTOR), 2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (dilation * 2 + 1, dilation * 2 + 1))
    text_zone_mask = cv2.dilate(text_zone_mask, kernel, iterations=1)
    return text_height, text_zone_mask


def _trim_line_at_gaps(
    x1: int, y1: int, x2: int, y2: int,
    edges: np.ndarray,
    min_seg_length: int,
    gap_threshold: int = WIRE_SEGMENT_GAP,
    text_zone_mask: np.ndarray | None = None,
) -> List[Tuple[int, int, int, int]]:
    """
    Walk dọc theo line trên ảnh edge. Nếu gặp gap (không có edge pixel
    hoặc nằm trong text zone) dài >= gap_threshold → cắt line tại đó.
    Chỉ trả segments >= min_seg_length.
    """
    length = int(np.hypot(x2 - x1, y2 - y1))
    if length < min_seg_length:
        return []

    n_pts = length + 1
    ts = np.linspace(0, 1, n_pts)
    xs = (x1 + ts * (x2 - x1)).astype(int)
    ys = (y1 + ts * (y2 - y1)).astype(int)

    h, w = edges.shape
    xs = np.clip(xs, 1, w - 2)
    ys = np.clip(ys, 1, h - 2)

    # Check 3×3 neighborhood cho mỗi sample point (tolerance ±1px)
    has_edge = np.zeros(n_pts, dtype=bool)
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            has_edge |= edges[ys + dy, xs + dx] > 0

    # Suppress edge signal trong text zones - điểm trong text = gap
    if text_zone_mask is not None:
        in_text_zone = text_zone_mask[ys, xs] > 0
        has_edge &= ~in_text_zone

    # Split thành segments tại gaps >= gap_threshold
    segments: List[Tuple[int, int, int, int]] = []
    seg_start = None
    gap_len = 0

    for i in range(n_pts):
        if has_edge[i]:
            if seg_start is None:
                seg_start = i
            gap_len = 0
        else:
            if seg_start is not None:
                gap_len += 1
                if gap_len >= gap_threshold:
                    seg_end = i - gap_len
                    if seg_end - seg_start >= min_seg_length:
                        segments.append((
                            int(xs[seg_start]), int(ys[seg_start]),
                            int(xs[seg_end]), int(ys[seg_end]),
                        ))
                    seg_start = None
                    gap_len = 0

    # Segment cuối
    if seg_start is not None:
        seg_end = n_pts - 1 - gap_len
        if seg_end - seg_start >= min_seg_length:
            segments.append((
                int(xs[seg_start]), int(ys[seg_start]),
                int(xs[seg_end]), int(ys[seg_end]),
            ))

    return segments


def _detect_wire_mask(
    gray: np.ndarray,
    img_bgr: np.ndarray | None = None,
    debug_img: np.ndarray | None = None,
) -> np.ndarray:
    """
    Detect wires trong schematic bằng Canny + Hough transform.
    minLineLength được tính adaptive dựa trên text size thực tế.
    Chỉ mask đường gần ngang (< 5°) hoặc gần dọc (> 85°).
    Sau detect, walk dọc edge image để cắt line tại gaps - tránh kéo dài vào text.

    Args:
        gray: ảnh grayscale
        debug_img: nếu != None, vẽ các wire detected lên ảnh này (BGR, màu đỏ)

    Returns: binary mask (255 = wire pixel)
    """
    # Adaptive threshold + text zone mask (color-aware nếu có ảnh BGR)
    text_height, text_zone_mask = _estimate_text_height(gray, img_bgr=img_bgr)
    min_line_length = max(
        text_height * WIRE_TEXT_HEIGHT_MULTIPLIER,
        WIRE_MIN_LINE_LENGTH_FLOOR,
    )

    edges = cv2.Canny(gray, WIRE_CANNY_LOW, WIRE_CANNY_HIGH)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=WIRE_HOUGH_THRESHOLD,
        minLineLength=min_line_length,
        maxLineGap=WIRE_MAX_GAP,
    )

    mask = np.zeros(gray.shape[:2], dtype=np.uint8)
    if lines is None:
        return mask, text_height

    n_wires = 0
    n_trimmed = 0
    for line in lines:
        x1, y1, x2, y2 = line[0]
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)

        # Chỉ xét đường gần ngang hoặc gần dọc
        angle = np.degrees(np.arctan2(dy, max(dx, 1)))
        if angle > WIRE_ANGLE_TOL and angle < (90 - WIRE_ANGLE_TOL):
            continue

        # Trim line tại gaps + text zones
        segments = _trim_line_at_gaps(
            x1, y1, x2, y2, edges, min_line_length,
            text_zone_mask=text_zone_mask,
        )
        if not segments:
            continue

        if len(segments) > 1 or (segments[0] != (x1, y1, x2, y2)):
            n_trimmed += 1

        for sx1, sy1, sx2, sy2 in segments:
            cv2.line(mask, (sx1, sy1), (sx2, sy2), 255, WIRE_MASK_THICKNESS)
            n_wires += 1
            if debug_img is not None:
                cv2.line(debug_img, (sx1, sy1), (sx2, sy2), (0, 0, 255), 2)

    # Debug: vẽ text zones (xanh lá, 30% opacity)
    if debug_img is not None:
        overlay = debug_img.copy()
        overlay[text_zone_mask > 0] = (0, 180, 0)
        cv2.addWeighted(overlay, 0.3, debug_img, 0.7, 0, dst=debug_img)

    # ── Supplementary: morphological border detection ──
    # Catches thick borders that Hough misses (connector outlines, table separators).
    # Uses multiple kernel sizes to catch both long continuous and short interrupted borders.
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Strip text zone from binary - prevents text strokes from being detected as borders
    if text_zone_mask is not None:
        binary_no_text = binary.copy()
        binary_no_text[text_zone_mask > 0] = 0
    else:
        binary_no_text = binary

    morph_mask = np.zeros(gray.shape[:2], dtype=np.uint8)

    # Vertical borders - multiple kernel sizes (long + short segments)
    for v_len in [max(text_height * 3, 60), max(text_height, 20)]:
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
        v_borders = cv2.morphologyEx(binary_no_text, cv2.MORPH_OPEN, v_kernel)
        morph_mask = cv2.bitwise_or(morph_mask, v_borders)

    # Horizontal borders - multiple kernel sizes
    for h_len in [max(text_height * 3, 60), max(text_height, 20)]:
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
        h_borders = cv2.morphologyEx(binary_no_text, cv2.MORPH_OPEN, h_kernel)
        morph_mask = cv2.bitwise_or(morph_mask, h_borders)

    # Dilate morph borders slightly (1px) to close small gaps
    morph_mask = cv2.dilate(morph_mask, np.ones((3, 3), np.uint8), iterations=1)
    mask = cv2.bitwise_or(mask, morph_mask)

    total_wire_px = np.count_nonzero(mask)
    if n_wires or total_wire_px:
        logger.info("Wire detection: %d Hough segments + morph borders → %d total wire px",
                     n_wires, total_wire_px)
    return mask, text_height


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def _preprocess(
    img: np.ndarray,
    debug_out: dict | None = None,
) -> Tuple[np.ndarray, int]:
    """
    Tiền xử lý ảnh trước OCR, tối ưu cho bản vẽ kỹ thuật:
      1. Upscale nếu ảnh quá nhỏ
      2. Chuyển grayscale
      3. Detect & remove wires (adaptive, line-aware OCR)
      4. Unsharp mask nhẹ – làm sắc nét cạnh chữ
      5. Trả lại (BGR, text_height) để OCR pipeline dùng text_height

    Args:
        debug_out: nếu truyền dict {}, sẽ ghi debug_out["wire_debug"] = ảnh BGR
                   với các wire detected vẽ đỏ lên.

    Returns:
        (processed_bgr, text_height) - text_height dùng cho multiline split + merge guard.
    """
    H, W = img.shape[:2]

    # 1. Upscale ảnh nhỏ
    short_side = min(H, W)
    if short_side < MIN_SHORT_SIDE:
        scale = MIN_SHORT_SIDE / short_side
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Tạo debug base từ ảnh sau upscale
    debug_base = img.copy() if debug_out is not None else None

    # 2. Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 3. Detect wires - do NOT inpaint/remove them.
    # Wires act as natural separators for OCR text detection.
    # Wire mask is used later in merge guard to prevent cross-wire merging.
    wire_mask, text_height = _detect_wire_mask(gray, img_bgr=img, debug_img=debug_base)
    if debug_out is not None:
        debug_out["wire_debug"] = debug_base
        debug_out["wire_mask"] = wire_mask

    # 4. Unsharp mask nhẹ – tăng nét chữ mà không tạo ringing artifacts
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.5)
    gray = cv2.addWeighted(gray, 1.2, blurred, -0.2, 0)

    # 5. Trả về (BGR, text_height, wire_mask)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), text_height, wire_mask


# ---------------------------------------------------------------------------
# PDF → list of OpenCV images
# ---------------------------------------------------------------------------

def _pdf_to_images(pdf_bytes: bytes, dpi: int = 600) -> List[np.ndarray]:
    """Chuyển từng trang PDF thành ảnh OpenCV (BGR)."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(pdf_bytes)
    total = len(pdf)
    logger.info("PDF có %d trang, render @ %d DPI", total, dpi)

    scale = dpi / 72.0
    images: List[np.ndarray] = []

    for page in pdf:
        bitmap = page.render(scale=scale, rotation=0)
        pil_img = bitmap.to_pil()
        img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        images.append(img)

    return images


# ---------------------------------------------------------------------------
# Tiling helpers
# ---------------------------------------------------------------------------

def _generate_tiles(
    img: np.ndarray,
    tile_size: int = TILE_SIZE,
    overlap: int = TILE_OVERLAP,
) -> List[Tuple[np.ndarray, int, int]]:
    """
    Chia ảnh thành các tile có overlap.

    Returns:
        List of (tile_img, x_offset, y_offset)
    """
    H, W = img.shape[:2]
    step = tile_size - overlap

    def _starts(length: int) -> List[int]:
        """Tính danh sách offset để tile không bị trùng và phủ hết chiều."""
        if length <= tile_size:
            return [0]
        positions = list(range(0, length - tile_size, step))
        # Đảm bảo tile cuối chạm đến cạnh
        if not positions or positions[-1] + tile_size < length:
            positions.append(length - tile_size)
        return positions

    tiles = []
    for y in _starts(H):
        for x in _starts(W):
            tile = img[y: y + tile_size, x: x + tile_size]
            tiles.append((tile, x, y))

    return tiles


def _offset_bbox(bbox_pts: List, x_off: int, y_off: int) -> List[List[int]]:
    """Cộng offset (x_off, y_off) vào 4 điểm bbox."""
    return [[int(pt[0]) + x_off, int(pt[1]) + y_off] for pt in bbox_pts]


def _bbox_to_rect(bbox_pts) -> Tuple[int, int, int, int]:
    """Chuyển 4-point bbox → (x1, y1, x2, y2)."""
    xs = [pt[0] for pt in bbox_pts]
    ys = [pt[1] for pt in bbox_pts]
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))


def _iou(a: Tuple, b: Tuple) -> float:
    """IoU giữa hai rect (x1, y1, x2, y2)."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)

    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _merge_bbox(a_pts, b_pts):
    """Gộp 2 bbox 4-point thành 1 bbox bao quanh cả hai."""
    all_pts = list(a_pts) + list(b_pts)
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def _split_compound_texts(ocr_results: List[Tuple]) -> List[Tuple]:
    """
    Tách các detection chứa separator (| ; ,) thành items riêng biệt.
    Ví dụ: 'RG_CN3| DF1-6DS-2C' → ['RG_CN3', 'DF1-6DS-2C']
    Chia bbox theo tỉ lệ chiều dài text.
    """
    import re as _re
    expanded: List[Tuple] = []

    for bbox, text, conf in ocr_results:
        parts = [p.strip() for p in _re.split(r'[|;{}()\[\]]', text) if p.strip()]
        if len(parts) <= 1:
            expanded.append((bbox, text, conf))
            continue

        rect = _bbox_to_rect(bbox)
        total_len = sum(len(p) for p in parts)
        if total_len == 0:
            expanded.append((bbox, text, conf))
            continue

        x_start = rect[0]
        total_w = rect[2] - rect[0]
        for part in parts:
            ratio = len(part) / total_len
            w = int(total_w * ratio)
            sub_bbox = [
                [x_start, rect[1]],
                [x_start + w, rect[1]],
                [x_start + w, rect[3]],
                [x_start, rect[3]],
            ]
            expanded.append((sub_bbox, part, conf))
            x_start += w

    return expanded


# Regex cho part_number_hyphen dạng d-d(-d)?
_PART_NUMBER_RE = re.compile(r'\d{1,5}-\d{3,7}(?:-\d{1,3})?')


def _split_merged_part_numbers(ocr_results: List[Tuple]) -> List[Tuple]:
    """
    Tách text chứa nhiều part number (dạng d-d-d) bị dính vào nhau do OCR.
    Ví dụ: '1-1827876-3L1-1827864-3' → ['1-1827876-3', '1-1827864-3']
           '53258-0429L.51,067-0400' → ['53258-0429', '51067-0400']
    Chia bbox theo tỉ lệ vị trí match trong text.
    """
    expanded: List[Tuple] = []

    for bbox, text, conf in ocr_results:
        matches = list(_PART_NUMBER_RE.finditer(text))
        if len(matches) <= 1:
            expanded.append((bbox, text, conf))
            continue

        # Nhiều part number trong 1 text → tách từng cái
        rect = _bbox_to_rect(bbox)
        total_w = rect[2] - rect[0]
        text_len = max(len(text), 1)

        for m in matches:
            part_text = m.group()
            ratio_start = m.start() / text_len
            ratio_end = m.end() / text_len
            x_start = rect[0] + int(total_w * ratio_start)
            x_end = rect[0] + int(total_w * ratio_end)

            sub_bbox = [
                [x_start, rect[1]],
                [x_end, rect[1]],
                [x_end, rect[3]],
                [x_start, rect[3]],
            ]
            expanded.append((sub_bbox, part_text, conf))

    return expanded


def _is_likely_bom_fragment(text: str) -> bool:
    """
    Kiểm tra text có phải fragment cần merge hay không.
    Fragment → nên merge. Nếu text dài VÀ hoàn chỉnh → không nên merge.
    """
    t = text.strip().replace('_', '-')
    t_nospace = t.replace(' ', '')
    # Fragment quá ngắn (vd: "3", "-6", "A") → nên merge
    if len(t_nospace) <= 3:
        return True
    # Text kết thúc bằng "-" → bị cắt giữa chừng (vd: "DFII-" từ "DFII-6DS-2C")
    if t.endswith('-'):
        return True
    # Text bắt đầu bằng "-" → phần sau bị tách (vd: "-6DS-2C", "-EB")
    if t.startswith('-'):
        return True
    # Text kết thúc bằng space (chưa hoàn chỉnh, vd: "To U" từ "To U-EB")
    if text.endswith(' ') or text != text.rstrip():
        return True
    # Short text ending with uppercase letter (likely cut, vd: "To U", "EXT")
    if len(t_nospace) <= 5 and t_nospace[-1:].isupper():
        return True
    return False


def _has_wire_between(rect_a: Tuple, rect_b: Tuple, wire_mask) -> bool:
    """Check if wire pixels exist between (or in overlap of) two boxes.

    Handles TWO cases:
    1. Gap between boxes → check wire in gap region
    2. Boxes OVERLAP horizontally → check wire in overlap column
       (this is the common case: OCR bbox spans across wire → both boxes overlap)
    """
    if wire_mask is None or not np.any(wire_mask):
        return False

    h, w = wire_mask.shape[:2]

    # Y range: shared vertical extent
    top_y = max(rect_a[1], rect_b[1])
    bot_y = min(rect_a[3], rect_b[3])
    if top_y >= bot_y:
        return False  # no vertical overlap → different rows

    # X range: gap or overlap
    gap_left = min(rect_a[2], rect_b[2])   # inner edges
    gap_right = max(rect_a[0], rect_b[0])

    if gap_left < gap_right:
        # Case 1: GAP between boxes
        check_x1, check_x2 = int(gap_left), int(gap_right)
    else:
        # Case 2: OVERLAP - check the overlap column for wire
        overlap_x1 = max(rect_a[0], rect_b[0])
        overlap_x2 = min(rect_a[2], rect_b[2])
        if overlap_x1 >= overlap_x2:
            return False  # complete containment
        check_x1, check_x2 = int(overlap_x1), int(overlap_x2)

    # Clamp to image bounds
    check_x1 = max(0, check_x1)
    check_x2 = min(w, check_x2)
    top_y = max(0, int(top_y))
    bot_y = min(h, int(bot_y))

    if check_x1 >= check_x2 or top_y >= bot_y:
        return False

    region = wire_mask[top_y:bot_y, check_x1:check_x2]
    wire_pixels = np.count_nonzero(region)
    region_height = bot_y - top_y

    has_wire = wire_pixels > region_height * 0.1  # very low threshold for thin wires

    return has_wire


def _merge_adjacent_fragments(ocr_results: List[Tuple], text_height: int = 0,
                               wire_mask=None) -> List[Tuple]:
    """
    Merge các text fragment nằm cạnh nhau trên cùng dòng ngang.

    Rules:
    - ONLY merge horizontally (same line) - NEVER vertically
    - Touching blocks (x_gap ≤ 5px) = tile split artifact → always merge
    - Non-touching: at least 1 side must be fragment (≤3 chars)
    - Guard: center-y must be within text_height * 0.4 (strict same-line check)
    - Guard: merged bbox must not be taller than text_height * 1.3
    - Guard: NO wire/line between boxes (wire_mask check)
    """
    if len(ocr_results) < 2:
        return ocr_results

    def sort_key(r):
        """Sort by y-center first (row), then x-left (left-to-right)."""
        rect = _bbox_to_rect(r[0])
        cy = (rect[1] + rect[3]) / 2
        return (cy, rect[0])

    sorted_results = sorted(ocr_results, key=sort_key)
    used = [False] * len(sorted_results)
    merged: List[Tuple] = []

    for i in range(len(sorted_results)):
        if used[i]:
            continue

        bbox_i, text_i, conf_i = sorted_results[i]
        rect_i = _bbox_to_rect(bbox_i)
        h_i = max(rect_i[3] - rect_i[1], 1)
        w_i = max(rect_i[2] - rect_i[0], 1)

        for j in range(i + 1, len(sorted_results)):
            if used[j]:
                continue

            bbox_j, text_j, conf_j = sorted_results[j]
            rect_j = _bbox_to_rect(bbox_j)
            h_j = max(rect_j[3] - rect_j[1], 1)
            w_j = max(rect_j[2] - rect_j[0], 1)

            # ── STRICT SAME-LINE CHECK ──
            # Center-y must be very close (prevents vertical merge of stacked items like BL/BL/BL)
            cy_i = (rect_i[1] + rect_i[3]) / 2
            cy_j = (rect_j[1] + rect_j[3]) / 2
            min_h = min(h_i, h_j)
            # Use text_height if available, otherwise min box height
            line_tolerance = (text_height * 0.4) if text_height > 0 else (min_h * 0.4)
            if abs(cy_i - cy_j) > line_tolerance:
                continue

            # ── HORIZONTAL PROXIMITY ──
            # x_gap = horizontal distance between boxes (negative = overlapping)
            x_gap = max(rect_j[0] - rect_i[2], rect_i[0] - rect_j[2])

            # Blocks must be horizontally adjacent, not vertically stacked
            # If boxes overlap more in Y than X, they are stacked → skip
            y_overlap = min(rect_i[3], rect_j[3]) - max(rect_i[1], rect_j[1])
            if y_overlap < min_h * 0.3:
                continue  # not enough y overlap = different rows

            # x_gap too large → different columns
            # Use avg bbox height (more stable than global text_height)
            avg_h = (h_i + h_j) / 2
            max_x_gap = min(avg_h * 1.5, 30)  # cap 30px absolute
            if x_gap > max_x_gap:
                continue

            # ── FRAGMENT CHECK ──
            # Tile boundary creates small gaps (≤5px) between halves of same text
            is_touching = x_gap <= 5  # reduced from 10 - avoids cross-cell merge like BK+P24
            if not is_touching and not _is_likely_bom_fragment(text_i) and not _is_likely_bom_fragment(text_j):
                continue

            # ── HEIGHT GUARD ──
            merged_h = max(rect_i[3], rect_j[3]) - min(rect_i[1], rect_j[1])
            max_line_h = (text_height * 1.3) if text_height > 0 else (min_h * 1.5)
            if merged_h > max_line_h:
                continue

            # ── CONTAINMENT GUARD ──
            # If one box is mostly inside the other → NOT a merge candidate
            # (should be handled by _containment_dedup, not merge)
            overlap_area = max(0, min(rect_i[2], rect_j[2]) - max(rect_i[0], rect_j[0])) * \
                           max(0, min(rect_i[3], rect_j[3]) - max(rect_i[1], rect_j[1]))
            area_j = max((rect_j[2] - rect_j[0]) * (rect_j[3] - rect_j[1]), 1)
            area_i = max((rect_i[2] - rect_i[0]) * (rect_i[3] - rect_i[1]), 1)
            if overlap_area > area_j * 0.7 or overlap_area > area_i * 0.7:
                continue  # one box contains the other → skip merge

            # ── WIRE CROSSING GUARD ──
            wire_blocked = _has_wire_between(rect_i, rect_j, wire_mask)
            if wire_blocked:
                continue

            # Xác định thứ tự trái→phải
            if rect_i[0] <= rect_j[0]:
                left_t, right_t = text_i.rstrip(), text_j.lstrip()
            else:
                left_t, right_t = text_j.rstrip(), text_i.lstrip()

            # Touching blocks: thêm space trừ khi có dash nối (BOM part number)
            # "cap" + "truyen" → "cap truyen" (space)
            # "DFII-" + "6DS" → "DFII-6DS" (dash nối, no space)
            sep = ""
            if is_touching and left_t and right_t:
                if left_t[-1] != '-' and right_t[0] != '-':
                    sep = " "

            combined = left_t + sep + right_t

            # Normalize sau merge
            combined = combined.replace('_', '-').replace(' -', '-').replace('- ', '-').strip()

            bbox_i = _merge_bbox(bbox_i, bbox_j)
            rect_i = _bbox_to_rect(bbox_i)
            h_i = max(rect_i[3] - rect_i[1], 1)
            text_i = combined
            conf_i = min(conf_i, conf_j)
            used[j] = True

        merged.append((bbox_i, text_i, conf_i))
        used[i] = True

    return merged


def _dedup_light(
    ocr_results: List[Tuple],
    iou_threshold: float = 0.8,
) -> List[Tuple]:
    """Light dedup - exact text match + high IoU only. Safe, no data loss.

    Used early in pipeline when bbox are still raw/unstable.
    Does NOT do fuzzy matching or overlap containment.
    """
    sorted_results = sorted(ocr_results, key=lambda r: r[2], reverse=True)
    kept: List[Tuple] = []
    kept_rects: List[Tuple] = []

    for result in sorted_results:
        bbox_pts, text, _ = result
        rect = _bbox_to_rect(bbox_pts)
        t = text.strip().lower()

        duplicate = False
        for i, kept_result in enumerate(kept):
            _, k_text, _ = kept_result
            if _iou(rect, kept_rects[i]) > iou_threshold:
                if t == k_text.strip().lower():
                    duplicate = True
                    break
        if not duplicate:
            kept.append(result)
            kept_rects.append(rect)

    removed = len(ocr_results) - len(kept)
    if removed:
        logger.info("Dedup light: %d → %d (removed %d exact duplicates)", len(ocr_results), len(kept), removed)
    return kept


def _early_sanity_filter(results: List[Tuple]) -> List[Tuple]:
    """Early sanity - remove obvious noise only. No bbox clipping.

    Removes: empty, pure symbols, 1-char, pure 1-2 digit numbers,
    pin/arrow patterns. Keeps everything else for downstream processing.
    """
    filtered = []
    for bbox, text, conf in results:
        t = text.strip()
        if not t:
            continue
        if re.match(r'^[\W_]+$', t):
            continue
        if len(t) == 1:
            continue
        if re.match(r'^\d{1,2}$', t):
            continue
        # Pin/arrow noise
        t_clean = t.replace(' ', '')
        if re.match(r'^[<>(]*\d{0,2}[A-Za-z]{1,2}[<>]+$', t_clean):
            continue
        if re.match(r'^[<>]+[A-Za-z]{1,2}\d{0,2}[<>()]*$', t_clean):
            continue
        if re.match(r'^([A-Za-z][<>])+$', t_clean):
            continue
        if re.match(r'^[<>]\s*\d{1,2}$', t) or re.match(r'^\d{1,2}\s*[<>]$', t):
            continue
        if re.match(r'^\(?[A-Za-z]\)?$', t):
            continue
        filtered.append((bbox, text, conf))
    removed = len(results) - len(filtered)
    if removed:
        logger.info("Early sanity: %d → %d (removed %d noise)", len(results), len(filtered), removed)
    return filtered


def _normalize_ocr_texts(results: List[Tuple]) -> List[Tuple]:
    """Normalize OCR text - fix common artifacts, standardize format.

    Run BEFORE merge so merge sees clean text.
    """
    normalized = []
    for bbox, text, conf in results:
        t = text.strip()
        t = t.replace('\u00a0', ' ')   # nbsp → space
        t = t.replace('_', '-')        # underscore → hyphen (BOM standard)
        t = t.replace('  ', ' ')       # double space → single
        normalized.append((bbox, t, conf))
    return normalized


def _normalize_ocr_text(text: str) -> str:
    """Normalize text for dedup comparison - handles OCR-confusable chars.

    Common OCR confusions: l↔1, O↔0, I↔1, B↔8, S↔5
    "LBL/1b" vs "LBL/lb" → same after normalization.
    """
    t = text.strip().lower()
    # Map confusable chars to canonical form
    t = t.replace('l', '1').replace('o', '0').replace('i', '1')
    # Remove spaces for comparison
    t = t.replace(' ', '')
    return t


def _overlap_ratio(rect_a: Tuple, rect_b: Tuple) -> float:
    """How much of rect_a is covered by rect_b (0.0 - 1.0)."""
    ax1, ay1, ax2, ay2 = rect_a
    bx1, by1, bx2, by2 = rect_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix1 >= ix2 or iy1 >= iy2:
        return 0.0
    intersection = (ix2 - ix1) * (iy2 - iy1)
    area_a = max((ax2 - ax1) * (ay2 - ay1), 1)
    return intersection / area_a


def _dedup_ocr_results(
    ocr_results: List[Tuple],
    iou_threshold: float = DEDUP_IOU_THRESHOLD,
) -> List[Tuple]:
    """
    Loại bỏ detection trùng lặp:
    1. IoU > threshold + text match (fuzzy) → remove lower confidence
    2. Box A nằm > 50% trong box B → remove box nhỏ hơn (tile overlap artifact)
    """
    # Sort: longer text first (prefer complete text), then higher confidence
    sorted_results = sorted(ocr_results, key=lambda r: (len(r[1].strip()), r[2]), reverse=True)
    kept: List[Tuple] = []
    kept_rects: List[Tuple] = []
    kept_norms: List[str] = []

    for result in sorted_results:
        bbox_pts, text, conf = result
        rect = _bbox_to_rect(bbox_pts)
        norm = _normalize_ocr_text(text)
        area = max((rect[2] - rect[0]) * (rect[3] - rect[1]), 1)

        duplicate = False
        for i, kept_result in enumerate(kept):
            k_rect = kept_rects[i]
            iou = _iou(rect, k_rect)

            # Rule 1: IoU > threshold + text match
            if iou > iou_threshold:
                if norm == kept_norms[i]:
                    duplicate = True
                    break
                if norm in kept_norms[i] or kept_norms[i] in norm:
                    duplicate = True
                    break

            # Rule 2: Overlap containment - box nằm > 50% trong box khác
            # Remove box nhỏ hơn (nó chỉ là mảnh vỡ của box lớn)
            overlap_in_kept = _overlap_ratio(rect, k_rect)
            overlap_in_new = _overlap_ratio(k_rect, rect)

            if overlap_in_kept > 0.5 or overlap_in_new > 0.5:
                # Current result (sorted by text length) is fragment of kept
                duplicate = True
                break

        if not duplicate:
            kept.append(result)
            kept_rects.append(rect)
            kept_norms.append(norm)

    removed = len(ocr_results) - len(kept)
    if removed:
        logger.info("Dedup: %d → %d (removed %d overlapping)", len(ocr_results), len(kept), removed)
    return kept


def _containment_dedup(ocr_results: List[Tuple]) -> List[Tuple]:
    """
    Loại bbox A nếu >70% diện tích A nằm trong bbox B VÀ text A là token-substring
    của text B → giữ B (dài hơn, đầy đủ hơn).

    Safety guards:
    - Số ngắn thuần túy (<= 4 chữ số) không bị remove (pin, terminal, v.v.)
    - Token boundary check: "123" in "ABC-123" OK, "123" in "ABC123XYZ" KHÔNG
    - Len ratio > 0.3: tránh remove "0400" khỏi "51067-0400" (khác nghĩa)
    - Confidence-aware: bbox j phải có conf >= 70% conf i
    """
    rects = [_bbox_to_rect(r[0]) for r in ocr_results]
    removed = set()

    for i in range(len(ocr_results)):
        if i in removed:
            continue
        for j in range(len(ocr_results)):
            if i == j or j in removed:
                continue

            area_i = (rects[i][2] - rects[i][0]) * (rects[i][3] - rects[i][1])
            if area_i <= 0:
                continue

            ix = max(0, min(rects[i][2], rects[j][2]) - max(rects[i][0], rects[j][0]))
            iy = max(0, min(rects[i][3], rects[j][3]) - max(rects[i][1], rects[j][1]))
            inter = ix * iy

            if inter / area_i < CONTAINMENT_AREA_THRESHOLD:
                continue

            ti = ocr_results[i][1].strip().lower()
            tj = ocr_results[j][1].strip().lower()
            conf_i = ocr_results[i][2]
            conf_j = ocr_results[j][2]

            # Guard: pure short digits thường có nghĩa riêng
            if ti.isdigit() and len(ti) <= 4:
                continue

            # Token-boundary check: "123" ∈ "ABC-123" OK, "123" ∈ "ABC123XYZ" KHÔNG
            if (re.search(rf"(?:^|[\W_]){re.escape(ti)}(?:[\W_]|$)", tj)
                    and len(tj) > len(ti)
                    and len(ti) > 3
                    and len(ti) / len(tj) > 0.3
                    and conf_j >= conf_i * 0.7):
                removed.add(i)
                break

    kept = [r for idx, r in enumerate(ocr_results) if idx not in removed]
    if removed:
        logger.info("Containment dedup: %d → %d (removed %d substrings)",
                    len(ocr_results), len(kept), len(removed))
    return kept


def _detect_multiline_candidates(
    ocr_results: List[Tuple], text_height: int,
) -> List[Tuple]:
    """Return list of (index, bbox, text, conf) where bbox_h >= text_height * 2.0.
    Skip vertical/rotated text (height >> width) - these are single-line rotated, not multiline.
    """
    candidates = []
    for i, (bbox, text, conf) in enumerate(ocr_results):
        rect = _bbox_to_rect(bbox)
        w = rect[2] - rect[0]
        h = rect[3] - rect[1]
        if w > 0 and h / w > 2.0:
            continue  # vertical text - not multiline
        if h >= text_height * 2.0:
            candidates.append((i, bbox, text, conf))
    candidates.sort(
        key=lambda t: _bbox_to_rect(t[1])[3] - _bbox_to_rect(t[1])[1],
        reverse=True,
    )
    return candidates


def _split_by_projection(bbox, processed_img) -> int | None:
    """Find horizontal projection valley. Returns split_y (image coords) or None."""
    rect = _bbox_to_rect(bbox)
    x1, y1, x2, y2 = rect
    ih, iw = processed_img.shape[:2]
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(iw, x2), min(ih, y2)
    if x2c <= x1c or y2c <= y1c:
        return None

    roi = processed_img[y1c:y2c, x1c:x2c]
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
    _, bin_roi = cv2.threshold(roi_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    h_proj = np.sum(bin_roi > 0, axis=1)
    if h_proj.max() == 0:
        return None

    mid_s, mid_e = int(len(h_proj) * 0.2), int(len(h_proj) * 0.8)
    mid = h_proj[mid_s:mid_e]
    if len(mid) == 0:
        return None

    best_row = mid_s + int(np.argmin(mid))
    if h_proj[best_row] >= h_proj.max() * PROJECTION_VALLEY_RATIO:
        return None
    return y1c + best_row


def _reocr_and_validate(
    bbox, split_y: int, processed_img: np.ndarray, orig_conf: float,
) -> List[Tuple] | None:
    """Re-OCR upper + lower crops. Returns list of (mapped_bbox, text, conf) or None."""
    rect = _bbox_to_rect(bbox)
    x1, y1, x2, y2 = rect
    ih, iw = processed_img.shape[:2]
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(iw, x2), min(ih, y2)

    subs = []
    for cy1, cy2 in [(y1c, split_y), (split_y, y2c)]:
        if cy2 - cy1 < 5:
            continue
        crop = processed_img[cy1:cy2, x1c:x2c]
        if crop.size == 0:
            continue
        for sub_bbox, sub_text, sub_conf in _readtext(crop):
            sub_text = sub_text.strip()
            if len(sub_text) < 2 or sub_conf < orig_conf * 0.5:
                continue
            if re.match(r'^[-/\\]$', sub_text):
                continue
            mapped = [[int(pt[0]) + x1c, int(pt[1]) + cy1] for pt in sub_bbox]
            subs.append((mapped, sub_text, sub_conf))

    if not subs:
        return None
    avg_conf = sum(c for _, _, c in subs) / len(subs)
    if avg_conf < orig_conf * 0.7:
        return None
    return subs


MAX_SPLIT_BOXES = 30    # max số bbox được thử split
MAX_SPLIT_SUBS = 100    # max tổng sub-results tạo ra từ re-OCR


def _split_multiline_bbox(
    ocr_results: List[Tuple],
    text_height: int,
    processed_img: np.ndarray,
) -> List[Tuple]:
    """
    Split bbox cao >= text_height * 2 bằng horizontal projection profile.
    Tìm valley → cắt bbox → RE-OCR từng sub-region.
    Kết quả giữ nguyên thứ tự bbox gốc (order-preserving via replacements dict).
    """
    if text_height <= 0:
        return ocr_results

    candidates = _detect_multiline_candidates(ocr_results, text_height)
    replacements = {}  # orig_idx → list of sub-results
    attempts = 0
    total_subs = 0

    for orig_idx, bbox, text, conf in candidates:
        if attempts >= MAX_SPLIT_BOXES or total_subs >= MAX_SPLIT_SUBS:
            break
        split_y = _split_by_projection(bbox, processed_img)
        if split_y is None:
            continue
        attempts += 1
        subs = _reocr_and_validate(bbox, split_y, processed_img, conf)
        if subs is None or len(subs) < 2:  # semantic: split must produce ≥2 parts
            continue
        replacements[orig_idx] = subs
        total_subs += len(subs)

    # Replace split originals IN-PLACE - order deterministic
    final = []
    for i, item in enumerate(ocr_results):
        if i in replacements:
            final.extend(replacements[i])
        else:
            final.append(item)

    logger.info(
        "Multi-line split: %d → %d (attempts=%d, split=%d)",
        len(ocr_results), len(final), attempts, len(replacements),
    )
    return final


def _clip_bbox_height(bbox, text_height: int):
    """Clip bbox height to ~1 line of text if it's too tall.

    BOM drawings have single-line text per cell. If OCR returns bbox
    that spans multiple lines (e.g. LBL/1r bbox covering LBL/1b too),
    clip it to text_height * 1.5 centered on the text center.
    """
    max_h = int(text_height * 1.5)
    rect = _bbox_to_rect(bbox)
    x1, y1, x2, y2 = rect
    h = y2 - y1

    if h <= max_h:
        return bbox  # already fine

    # Center the clipped bbox on the original center
    cy = (y1 + y2) / 2
    new_y1 = int(cy - max_h / 2)
    new_y2 = new_y1 + max_h

    return [
        [bbox[0][0], new_y1],  # top-left
        [bbox[1][0], new_y1],  # top-right
        [bbox[2][0], new_y2],  # bottom-right
        [bbox[3][0], new_y2],  # bottom-left
    ]


def _strip_angle_brackets(results: List[Tuple]) -> List[Tuple]:
    """Strip text at < or > boundaries and SHRINK bbox to match kept portion.

    "P24A >4B>" → "P24A" (bbox shrinks to left portion)
    "<3A< IN3"  → "IN3"  (bbox shrinks to right portion)
    "E48 > 1 >" → "E48"  (bbox shrinks to left portion)
    """
    cleaned = []
    for bbox, text, conf in results:
        t = text.strip()
        if '<' not in t and '>' not in t:
            cleaned.append((bbox, t, conf))
            continue

        orig_len = max(len(t), 1)
        parts = re.split(r'\s*[<>]+\s*', t)
        meaningful = [p.strip() for p in parts if p.strip() and len(p.strip()) >= 2
                      and not re.match(r'^\d{1,2}[A-Z]?$', p.strip())]
        if not meaningful:
            continue

        best = max(meaningful, key=len)
        if best == t:
            cleaned.append((bbox, t, conf))
            continue

        # Shrink bbox proportionally to kept text
        rect = _bbox_to_rect(bbox)
        x1, y1, x2, y2 = rect
        w = x2 - x1

        best_start = t.find(best)
        if best_start < 0:
            best_start = 0
        best_end = best_start + len(best)

        new_x1 = int(x1 + w * (best_start / orig_len))
        new_x2 = int(x1 + w * (best_end / orig_len))
        # Ensure minimum width
        if new_x2 - new_x1 < 10:
            new_x2 = new_x1 + max(int(w * 0.5), 10)

        new_bbox = [[new_x1, y1], [new_x2, y1], [new_x2, y2], [new_x1, y2]]
        cleaned.append((new_bbox, best, conf))
    return cleaned


def _final_sanity_filter(results: List[Tuple], text_height: int) -> List[Tuple]:
    """
    Post-processing sanity filter:
    1. Remove low confidence noise
    2. Remove pure-punctuation text
    3. Clip oversized bbox to single text line height
    4. Remove too-small or too-wide-aspect-ratio boxes
    """
    if text_height <= 0:
        return results

    filtered = []
    clipped = 0
    for bbox, text, conf in results:
        if conf < MIN_CONFIDENCE:
            continue
        t = text.strip()
        if re.match(r'^[\W_]+$', t):
            continue  # domain noise: "---", "///", "|||"

        # Single character (1, 2, a, b, etc.) - not BOM-meaningful
        if len(t) == 1:
            continue

        # Pure digits 1-2 chars (pin numbers: "41", "21", "3", etc.)
        if re.match(r'^\d{1,2}$', t):
            continue

        # Pin/arrow noise: letter(s) + angle brackets, with or without digits
        # Matches: "A<", "B<", "B< B <", "8B<", "9B<", "Ja<", ">2A", "<8B<", "(G", etc.
        # Pattern: optional digits/brackets + 1-2 letters + angle brackets (any combo)
        t_cleaned = t.replace(' ', '')
        if re.match(r'^[<>(]*\d{0,2}[A-Za-z]{1,2}[<>]+$', t_cleaned):
            continue
        if re.match(r'^[<>]+[A-Za-z]{1,2}\d{0,2}[<>()]*$', t_cleaned):
            continue
        # Repeated pattern: "B< B <" → after space removal = "B<B<"
        if re.match(r'^([A-Za-z][<>])+$', t_cleaned):
            continue

        # OCR misread: digit + angle brackets (e.g. "4 <", "3 <", "> 2", "< 5")
        if re.match(r'^[<>]\s*\d{1,2}$', t) or re.match(r'^\d{1,2}\s*[<>]$', t):
            continue

        # Parenthesized single char: "(G", "(A" - OCR artifact from connector symbols
        if re.match(r'^\(?[A-Za-z]\)?$', t):
            continue

        rect = _bbox_to_rect(bbox)
        h = rect[3] - rect[1]
        w = rect[2] - rect[0]

        # Clip oversized bbox to single line height
        # Skip clip for rotated/vertical text (height >> width)
        is_vertical = w > 0 and h / w > 2.0
        if h > text_height * 1.8 and not is_vertical:
            bbox = _clip_bbox_height(bbox, text_height)
            clipped += 1

        if h < text_height * 0.3 and len(t) > 4:
            continue
        if w / max(h, 1) > 20 and len(t) < 6:
            continue
        filtered.append((bbox, text, conf))

    removed = len(results) - len(filtered)
    if removed or clipped:
        logger.info("Final sanity filter: %d → %d (removed %d, clipped %d bbox heights)",
                    len(results), len(filtered), removed, clipped)
    return filtered


def _dump_pipeline_stage(results: List[Tuple], stage_name: str, debug_out: dict | None):
    """Save pipeline stage results to debug_out for JSON dump later."""
    if debug_out is None:
        return
    stages = debug_out.setdefault("pipeline_stages", {})
    stages[stage_name] = [
        {"text": text, "confidence": round(conf, 4),
         "bbox": [[int(p[0]), int(p[1])] for p in bbox]}
        for bbox, text, conf in results
    ]


def _ocr_with_tiling(
    img: np.ndarray,
    label: str,
    debug_out: dict | None = None,
    zone_mask: np.ndarray | None = None,
) -> List[Tuple]:
    """
    OCR toàn bộ ảnh bằng tiling nếu ảnh lớn, ngược lại OCR trực tiếp.
    Trả về list of (bbox_4pts_in_original_coords, text, confidence).

    Args:
        zone_mask: binary mask same size as img (255=keep, 0=skip).
                   Applied AFTER preprocessing (wire detection runs on full image).
    """
    H_orig, W_orig = img.shape[:2]

    # ── Phase 9: Crop to zone bounding box BEFORE processing ──
    # Reduces image size → fewer tiles, less memory, faster OCR.
    # Crop offset added back to all bbox coordinates at the end.
    crop_x_offset, crop_y_offset = 0, 0
    if zone_mask is not None:
        # Resize mask to image size if needed
        if zone_mask.shape[:2] != (H_orig, W_orig):
            zone_mask = cv2.resize(zone_mask, (W_orig, H_orig), interpolation=cv2.INTER_NEAREST)

        # Crop image + mask to zone bounding box
        img, zone_mask, crop_x_offset, crop_y_offset = _crop_to_zones(img, zone_mask)

    H, W = img.shape[:2]

    # Apply zone mask - white out exclude areas within the crop
    if zone_mask is not None:
        preprocess_img = img.copy()
        preprocess_img[zone_mask == 0] = [255, 255, 255]
    else:
        preprocess_img = img

    # Preprocess (wire detection + sharpen) - chỉ xử lý vùng đã mask
    processed, text_height, wire_mask_detected = _preprocess(preprocess_img, debug_out=debug_out)
    # Tọa độ tile/bbox dựa trên ảnh đã preprocess (có thể đã upscale)
    pH, pW = processed.shape[:2]
    scale_x = pW / W
    scale_y = pH / H

    # CRITICAL: resize wire_mask to match bbox coordinate space (cropped, pre-upscale).
    # Wire mask is at preprocessed (upscaled) size. Bbox get scaled back to cropped size.
    # Must dilate BEFORE resize to prevent thin wire lines (1-3px) from disappearing.
    if wire_mask_detected is not None and (scale_x != 1.0 or scale_y != 1.0):
        # Dilate to thicken wire lines before downscale
        dilate_kernel = np.ones((3, 3), np.uint8)
        wire_mask_detected = cv2.dilate(wire_mask_detected, dilate_kernel, iterations=2)
        wire_mask_detected = cv2.resize(wire_mask_detected, (W, H), interpolation=cv2.INTER_NEAREST)

    if max(pH, pW) <= TILE_THRESHOLD:
        results = _readtext(processed)
        # Map tọa độ về ảnh gốc nếu đã upscale
        if scale_x != 1.0 or scale_y != 1.0:
            results = [
                ([[int(pt[0] / scale_x), int(pt[1] / scale_y)] for pt in bbox], text, conf)
                for bbox, text, conf in results
            ]
        # Same pipeline as tiling path (Phase 10 revised order)
        results = _dedup_light(results)
        results = _early_sanity_filter(results)
        results = _normalize_ocr_texts(results)
        results = _split_multiline_bbox(results, text_height, processed)
        results = _dedup_light(results)
        results = _containment_dedup(results)
        results = _split_compound_texts(results)
        results = _split_merged_part_numbers(results)
        results = _merge_adjacent_fragments(results, text_height=text_height, wire_mask=wire_mask_detected)
        results = _dedup_ocr_results(results)
        results = _strip_angle_brackets(results)
        results = _final_sanity_filter(results, text_height)
        # Map coordinates back to original image (add crop offset)
        if crop_x_offset or crop_y_offset:
            results = [
                ([[pt[0] + crop_x_offset, pt[1] + crop_y_offset] for pt in bbox], text, conf)
                for bbox, text, conf in results
            ]
        logger.info("[%s] OCR xong – %d detections (sau full pipeline)", label, len(results))
        return results

    # Tiling (trên ảnh đã preprocess)
    tiles = _generate_tiles(processed)
    n_tiles = len(tiles)
    logger.info("[%s] Ảnh lớn (%dx%d) → %d tiles, OCR từng tile...", label, W, H, n_tiles)

    all_results: List[Tuple] = []
    for tile, x_off, y_off in tiles:
        tile_results = _readtext(tile)
        # Map tọa độ về ảnh đã preprocess, sau đó về ảnh gốc
        for bbox_pts, text, conf in tile_results:
            mapped_bbox = _offset_bbox(bbox_pts, x_off, y_off)
            if scale_x != 1.0 or scale_y != 1.0:
                mapped_bbox = [[int(pt[0] / scale_x), int(pt[1] / scale_y)] for pt in mapped_bbox]
            all_results.append((mapped_bbox, text, conf))

    logger.info("[%s] Tất cả tiles xong – tổng %d raw detections", label, len(all_results))
    _dump_pipeline_stage(all_results, "01_raw_ocr", debug_out)

    # 01. Light dedup - exact text + high IoU only (safe, no data loss)
    results = _dedup_light(all_results)
    _dump_pipeline_stage(results, "02_dedup_light", debug_out)

    # 02. Early sanity - remove obvious noise before any processing
    results = _early_sanity_filter(results)
    _dump_pipeline_stage(results, "03_early_sanity", debug_out)

    # 03. Normalize text - fix OCR artifacts, standardize
    results = _normalize_ocr_texts(results)
    _dump_pipeline_stage(results, "04_normalize", debug_out)

    # 04. Split multiline - tall bbox → projection split
    results = _split_multiline_bbox(results, text_height, processed)
    _dump_pipeline_stage(results, "05_split_multiline", debug_out)

    # 05. Light dedup again after split
    results = _dedup_light(results)
    _dump_pipeline_stage(results, "06_dedup_light2", debug_out)

    # 06. Containment dedup
    results = _containment_dedup(results)
    _dump_pipeline_stage(results, "07_containment", debug_out)

    # 07-08. Split compounds + part numbers
    results = _split_compound_texts(results)
    results = _split_merged_part_numbers(results)
    _dump_pipeline_stage(results, "08_splits", debug_out)

    # 09. Merge adjacent fragments (with wire guard)
    results = _merge_adjacent_fragments(results, text_height=text_height, wire_mask=wire_mask_detected)
    _dump_pipeline_stage(results, "09_merge", debug_out)

    # 10. Fuzzy dedup - only AFTER merge when bbox are stable
    results = _dedup_ocr_results(results)
    _dump_pipeline_stage(results, "10_dedup_fuzzy", debug_out)

    # 11. Strip angle brackets - AFTER merge, before final filter
    results = _strip_angle_brackets(results)
    _dump_pipeline_stage(results, "11_strip_angles", debug_out)

    # 12. Final sanity - clip bbox, validate, remove invalid
    results = _final_sanity_filter(results, text_height)
    _dump_pipeline_stage(results, "12_final_sanity", debug_out)

    # Map coordinates back to original image (add crop offset)
    if crop_x_offset or crop_y_offset:
        results = [
            ([[pt[0] + crop_x_offset, pt[1] + crop_y_offset] for pt in bbox], text, conf)
            for bbox, text, conf in results
        ]
    logger.info("[%s] OCR pipeline: raw=%d → final=%d detections", label, len(all_results), len(results))
    return results


# ---------------------------------------------------------------------------
# OCR một ảnh → (classified_items, raw_results)
# ---------------------------------------------------------------------------

def _ocr_single_image(
    img: np.ndarray,
    page: int | None = None,
    debug_out: dict | None = None,
    zone_mask: np.ndarray | None = None,
) -> Tuple[List[BomItem], List[dict]]:
    """Chạy OCR (có tiling) + classify trên một ảnh."""
    page_label = f"trang {page}" if page else "ảnh"

    ocr_results = _ocr_with_tiling(img, label=page_label, debug_out=debug_out, zone_mask=zone_mask)

    classified, raw = classify_texts(ocr_results)

    if page is not None:
        for item in classified:
            item.page = page

    logger.info(
        "[%s] Phân loại xong – classified=%d / ignored+unmatched=%d",
        page_label, len(classified), len(raw) - len(classified),
    )
    return classified, raw


# ---------------------------------------------------------------------------
# Entry point – background job (sync)
# ---------------------------------------------------------------------------

def _ocr_single_image_raw(
    img: np.ndarray,
    page: int | None = None,
    debug_out: dict | None = None,
    zone_mask: np.ndarray | None = None,
) -> List[Tuple]:
    """Chạy OCR (có tiling) KHÔNG classify – trả raw results sau dedup+split+merge."""
    page_label = f"trang {page}" if page else "ảnh"
    ocr_results = _ocr_with_tiling(img, label=page_label, debug_out=debug_out, zone_mask=zone_mask)
    return ocr_results


def _send_callback(
    callback_url: str,
    scan_id_external: str,
    ocr_blocks: List[dict],
    source_image_base64: str | None = None,
    error: str | None = None,
) -> None:
    """POST raw OCR results về ABP - delegates to shared callback_client."""
    from app.core.callback_client import send_callback_sync, BOM_CONFIG
    from app.core.setting import get_settings
    settings = get_settings()

    payload = {
        "scanId": scan_id_external,
        "status": "failed" if error else "done",
        "error": error,
        "blocks": ocr_blocks,
        "sourceImageBase64": source_image_base64,
    }

    send_callback_sync(
        callback_url, payload, f"scan-{scan_id_external}",
        hmac_secret=settings.hmac_secret if settings.is_hmac_enabled else "",
        debug=settings.debug,
        config=BOM_CONFIG,
    )


def _draw_ocr_bboxes(img: np.ndarray, ocr_results: List[Tuple]) -> np.ndarray:
    """Vẽ bbox xanh lá + text label nhỏ lên ảnh từ raw OCR results."""
    annotated = img.copy()
    color = (0, 200, 0)  # green BGR
    for bbox_pts, text, conf in ocr_results:
        pts = np.array(bbox_pts, dtype=np.int32)
        cv2.polylines(annotated, [pts], isClosed=True, color=color, thickness=2)
        x, y = int(pts[0][0]), int(pts[0][1]) - 4
        label = f"{text} ({conf:.0%})"
        cv2.putText(
            annotated, label, (x, max(y, 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA,
        )
    return annotated


def _calculate_rotation_angle(points) -> float:
    """Calculate rotation angle of text from bounding box points.

    Uses the longest edge of the 4-point polygon as the text direction.
    Returns angle in degrees, normalized to -90..+90 range.
    """
    if len(points) < 2:
        return 0.0

    if len(points) >= 4:
        p1, p2, p3 = points[0], points[1], points[2]
        dx1 = p2[0] - p1[0]
        dy1 = p2[1] - p1[1]
        len1_sq = dx1 * dx1 + dy1 * dy1
        dx2 = p3[0] - p2[0]
        dy2 = p3[1] - p2[1]
        len2_sq = dx2 * dx2 + dy2 * dy2
        if len1_sq >= len2_sq:
            dx, dy = dx1, dy1
        else:
            dx, dy = dx2, dy2
    else:
        p1, p2 = points[0], points[1]
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]

    if dx == 0 and dy == 0:
        return 0.0
    angle = np.degrees(np.arctan2(dy, dx))
    if angle >= 90:
        angle -= 180
    elif angle < -90:
        angle += 180
    return float(angle)


def _ocr_results_to_blocks(
    ocr_results: List[Tuple],
    page: int | None = None,
) -> List[dict]:
    """Convert OCR tuples to callback block dicts."""
    blocks = []
    for bbox_pts, text, confidence in ocr_results:
        bbox = [[int(pt[0]), int(pt[1])] for pt in bbox_pts]
        rotation = _calculate_rotation_angle(bbox)
        # Vertical text heuristic: tall narrow bbox with near-zero angle → likely vertical
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        bw = max(xs) - min(xs)
        bh = max(ys) - min(ys)
        if abs(rotation) < 5 and bw > 0 and bh / bw > 2.0:
            rotation = -90.0
        blocks.append({
            "text": text,
            "confidence": round(float(confidence), 4),
            "bbox": bbox,
            "rotation": round(rotation, 2),
            "page": page,
        })
    return blocks


def process_bom_scan(
    scan_id: int,
    file_bytes: bytes,
    filename: str,
    content_type: str,
    callback_url: str | None = None,
    scan_id_external: str | None = None,
    zones_json: str | None = None,
) -> None:
    """
    Background job (sync) – chạy trong thread pool.

    Có 2 mode:
    - **Local mode** (callback_url=None): OCR → classify → lưu local → response.json
    - **Callback mode** (callback_url set): OCR → dedup/split/merge → POST raw blocks về ABP
      ABP sẽ tự classify. Vẫn lưu local để debug.
    """
    try:
        save_status(scan_id, "processing")
        logger.info("[scan %d] Bắt đầu xử lý: '%s' (%s, %d bytes) callback=%s",
                    scan_id, filename, content_type, len(file_bytes),
                    callback_url or "(local)")

        is_pdf = content_type == "application/pdf" or file_bytes[:4] == b"%PDF"

        # Parse zones for masking (frontend canvas space → Python pixel space)
        zones = _parse_zones(zones_json)
        if zones:
            logger.info("[scan %d] Zones defined: %d zones", scan_id, len(zones))

        wire_debug_imgs: List[np.ndarray | None] = []

        # ----- PDF -----
        if is_pdf:
            logger.info("[scan %d] Xử lý PDF...", scan_id)
            page_imgs = _pdf_to_images(file_bytes)
            total_pages = len(page_imgs)

            all_ocr_tuples: List[Tuple] = []    # cho classifier trace (debug)
            all_classified: List[BomItem] = []
            all_raw: List[dict] = []
            annotated_imgs: List[np.ndarray] = []
            all_callback_blocks: List[dict] = []

            for page_num, img in enumerate(page_imgs, start=1):
                debug_out: dict = {}

                # Build zone mask (wire detection runs on FULL image, mask applied after)
                zone_mask = _build_zone_mask(img.shape, zones, page_num, is_pdf=True) if zones else None

                if zone_mask is not None and not np.any(zone_mask):
                    # Entire page masked out → skip OCR entirely
                    logger.info("[scan %d] Page %d: all zones excluded, skipping OCR", scan_id, page_num)
                    annotated_imgs.append(img.copy())
                    wire_debug_imgs.append(None)
                    continue

                if callback_url:
                    # Callback mode: OCR with zone mask (wire detect on full img, mask after)
                    ocr_results = _ocr_single_image_raw(img, page=page_num, debug_out=debug_out,
                                                         zone_mask=zone_mask)
                    all_callback_blocks.extend(_ocr_results_to_blocks(ocr_results, page=page_num))
                    all_ocr_tuples.extend(ocr_results)
                    annotated_imgs.append(img.copy())
                else:
                    # Local mode: OCR + classify with zone mask
                    classified, raw = _ocr_single_image(img, page=page_num, debug_out=debug_out,
                                                         zone_mask=zone_mask)
                    all_classified.extend(classified)
                    all_raw.extend(raw)
                    annotated_imgs.append(draw_annotated(img, classified))

                wire_debug_imgs.append(debug_out.get("wire_debug"))

            file_ext = ".pdf"

        # ----- Ảnh đơn -----
        else:
            logger.info("[scan %d] Xử lý ảnh đơn...", scan_id)
            np_arr = np.frombuffer(file_bytes, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Không thể decode ảnh từ file: {filename}")

            debug_out: dict = {}
            total_pages = 1
            all_callback_blocks: List[dict] = []

            all_ocr_tuples: List[Tuple] = []

            # Build zone mask for single image (page=1)
            zone_mask = _build_zone_mask(img.shape, zones, 1, is_pdf=False) if zones else None

            if callback_url:
                ocr_results = _ocr_single_image_raw(img, debug_out=debug_out, zone_mask=zone_mask)
                all_callback_blocks = _ocr_results_to_blocks(ocr_results)
                all_ocr_tuples = list(ocr_results)
                all_classified = []
                all_raw = []
                annotated_imgs = [img.copy()]
            else:
                all_classified, all_raw = _ocr_single_image(img, debug_out=debug_out)
                annotated_imgs = [draw_annotated(img, all_classified)]

            wire_debug_imgs = [debug_out.get("wire_debug")]

            suffix = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ".jpg"
            file_ext = suffix

        # ----- Lưu wire debug images -----
        scan_dir = _BASE_DIR / str(scan_id)
        scan_dir.mkdir(parents=True, exist_ok=True)
        for idx, wd_img in enumerate(wire_debug_imgs, start=1):
            if wd_img is None:
                continue
            if len(wire_debug_imgs) == 1:
                wd_name = "wire_debug.png"
            else:
                wd_name = f"wire_debug_page_{idx}.png"
            cv2.imwrite(
                str(scan_dir / wd_name), wd_img,
                [cv2.IMWRITE_PNG_COMPRESSION, 3],
            )

        # ----- Pipeline stages debug (mỗi giai đoạn hậu xử lý) -----
        if debug_out and "pipeline_stages" in debug_out:
            stages_path = scan_dir / "pipeline_stages.json"
            with open(stages_path, "w", encoding="utf-8") as f:
                json.dump(debug_out["pipeline_stages"], f, ensure_ascii=False, indent=2)

        # ----- Classifier trace (Python hardcoded patterns, chỉ để debug) -----
        if callback_url and all_ocr_tuples:
            _, classifier_trace = classify_texts(all_ocr_tuples)
            trace_path = scan_dir / "classifier_trace.json"
            with open(trace_path, "w", encoding="utf-8") as f:
                json.dump(classifier_trace, f, ensure_ascii=False, indent=2)

        # ----- Callback mode: POST về ABP -----
        if callback_url and scan_id_external:
            # Encode annotated image (trang đầu hoặc ảnh đơn) thành base64 PNG cho ABP
            source_b64 = None
            if len(annotated_imgs) > 0:
                _, png_buf = cv2.imencode(".png", annotated_imgs[0])
                source_b64 = base64.b64encode(png_buf.tobytes()).decode("ascii")

            logger.info("[scan %d] Callback: gửi %d blocks về %s",
                        scan_id, len(all_callback_blocks), callback_url)
            _send_callback(
                callback_url=callback_url,
                scan_id_external=scan_id_external,
                ocr_blocks=all_callback_blocks,
                source_image_base64=source_b64,
            )
            save_status(scan_id, "completed")
            logger.info("[scan %d] Callback mode hoàn tất – %d blocks sent",
                        scan_id, len(all_callback_blocks))
            return

        # ----- Local mode: lưu kết quả -----
        paths = save_scan_result(
            scan_id=scan_id,
            file_bytes=file_bytes,
            file_ext=file_ext,
            raw_results=all_raw,
            classified_items=all_classified,
            annotated_imgs=annotated_imgs,
        )

        # ----- Lưu response + cập nhật status -----
        response = BomScanResponse(
            id=scan_id,
            status="completed",
            total_pages=total_pages,
            total_detected=len(all_raw),
            total_classified=len(all_classified),
            items=all_classified,
            paths=paths,
        )
        save_response(scan_id, response.model_dump())
        save_status(scan_id, "completed")

        logger.info(
            "[scan %d] Hoàn tất – pages=%d detected=%d classified=%d",
            scan_id, total_pages, len(all_raw), len(all_classified),
        )

    except Exception as e:
        logger.exception("[scan %d] Lỗi xử lý: %s", scan_id, e)
        save_status(scan_id, "error", str(e))
        # Callback error nếu có callback_url
        if callback_url and scan_id_external:
            _send_callback(
                callback_url=callback_url,
                scan_id_external=scan_id_external,
                ocr_blocks=[],
                error=str(e),
            )
