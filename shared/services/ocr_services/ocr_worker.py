"""
OCR Worker Module

Top-level picklable functions that run in ProcessPoolExecutor worker processes.
Each worker process loads PaddleOCR model(s) once at init and caches them
for all subsequent requests handled by that process.

All functions in this module are MODULE-LEVEL (not methods) so they are
picklable by ProcessPoolExecutor on Windows (spawn start method).
"""

import io
import logging
import os
import uuid
from datetime import datetime
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# =============================================================================
# Process-local globals (each worker process has its own copy)
# =============================================================================
_worker_ocr_instances: Dict[str, object] = {}
_worker_settings: dict = {}
_worker_tiling_service = None
_worker_preprocessor = None


# =============================================================================
# Worker lifecycle
# =============================================================================

def worker_initializer(settings_dict: dict) -> None:
    """
    Called ONCE when each worker process starts.
    Loads PaddleOCR model for the primary language.
    """
    global _worker_settings
    _worker_settings = settings_dict

    pid = os.getpid()
    logger.info(f"[Worker PID={pid}] Initializing OCR worker process")

    primary_lang = settings_dict.get("primary_input_language")
    if primary_lang:
        logger.info(f"[Worker PID={pid}] Pre-loading PaddleOCR model for lang: {primary_lang}")
        _get_worker_paddle_instance(primary_lang)

    _get_worker_tiling_service()
    _get_worker_preprocessor()

    logger.info(f"[Worker PID={pid}] Worker initialization complete")


# =============================================================================
# Process-local lazy singletons
# =============================================================================

def _get_worker_paddle_instance(lang: str):
    """Get or create PaddleOCR instance. Cached per-process, per-language."""
    global _worker_ocr_instances

    if lang not in _worker_ocr_instances:
        from paddleocr import PaddleOCR

        pid = os.getpid()
        logger.info(f"[Worker PID={pid}] Loading PaddleOCR model for lang: {lang}")

        ocr_config = {
            "use_angle_cls": True,
            "lang": lang,
            "use_gpu": _worker_settings.get("ocr_use_gpu", False),
            "show_log": _worker_settings.get("debug", False),
            "det_limit_side_len": 2560,
            "det_db_box_thresh": 0.5,
            "det_db_thresh": 0.25,
        }

        det_model_dir = _worker_settings.get("ocr_det_model_dir")
        if det_model_dir:
            ocr_config["det_model_dir"] = det_model_dir
        rec_model_dir = _worker_settings.get("ocr_rec_model_dir")
        if rec_model_dir:
            ocr_config["rec_model_dir"] = rec_model_dir
        cls_model_dir = _worker_settings.get("ocr_cls_model_dir")
        if cls_model_dir:
            ocr_config["cls_model_dir"] = cls_model_dir

        _worker_ocr_instances[lang] = PaddleOCR(**ocr_config)
        logger.info(f"[Worker PID={pid}] PaddleOCR model for '{lang}' loaded successfully")

    return _worker_ocr_instances[lang]


def _get_worker_tiling_service():
    """Get or create process-local TilingService instance."""
    global _worker_tiling_service
    if _worker_tiling_service is None:
        from shared.utils.ocr_utils.tiling_service import TilingService
        _worker_tiling_service = TilingService()
    return _worker_tiling_service


def _get_worker_preprocessor():
    """Get or create process-local ImagePreprocessor instance."""
    global _worker_preprocessor
    if _worker_preprocessor is None:
        from shared.utils.ocr_utils.preprocessing import PreprocessingLevel, get_preprocessor
        _worker_preprocessor = get_preprocessor(PreprocessingLevel.STANDARD)
    return _worker_preprocessor


# =============================================================================
# OCR helper functions (run inside worker process)
# =============================================================================

def _calculate_rotation_angle(points: List[List[float]]) -> float:
    """Calculate rotation angle of text from bounding box points."""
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


def _ocr_single_tile(tile_image: np.ndarray, ocr_instance) -> list:
    """Run OCR on a single tile image. Returns raw PaddleOCR results."""
    result = ocr_instance.ocr(tile_image, cls=True)
    if result and result[0]:
        return result[0]
    return []


def _parse_ocr_results(raw_results: list) -> list:
    """Parse raw PaddleOCR results into TextBox objects."""
    from shared.schemas.drawing_translation import BoundingBox, TextBox

    text_boxes = []
    for line in raw_results:
        bbox_points = line[0]
        text, confidence = line[1]

        points = [[float(p[0]), float(p[1])] for p in bbox_points]
        x_coords = [p[0] for p in points]
        y_coords = [p[1] for p in points]
        rotation = _calculate_rotation_angle(points)

        bb_width = max(x_coords) - min(x_coords)
        bb_height = max(y_coords) - min(y_coords)

        if abs(rotation) < 5 and bb_width > 0 and bb_height / bb_width > 2.0:
            rotation = -90.0

        bbox = BoundingBox(
            x=min(x_coords),
            y=min(y_coords),
            width=bb_width,
            height=bb_height,
            points=points,
            rotation_angle=rotation,
        )

        text_box = TextBox(
            id=str(uuid.uuid4()),
            text=text,
            confidence=float(confidence),
            bounding_box=bbox,
        )
        text_boxes.append(text_box)

    return text_boxes


def _process_with_tiling(image: np.ndarray, lang: str) -> list:
    """
    Process image using tiled approach.

    Pipeline:
    1. Cut tiles at 640x640 and 1280x1280
    2. OCR each tile
    3. Normalize coordinates back to original image
    4. Re-detect skewed text regions
    5. Deduplicate, remove contained, merge overlapping, merge lines, filter numeric
    """
    from shared.utils.ocr_utils.tiling_service import TILE_LARGE, TILE_SMALL

    ocr_instance = _get_worker_paddle_instance(lang)
    tiling = _get_worker_tiling_service()
    tile_configs = [TILE_SMALL, TILE_LARGE]

    all_text_boxes = []

    for tile_config in tile_configs:
        tiles = tiling.cut_tiles(image, tile_config)
        for tile in tiles:
            raw_results = _ocr_single_tile(tile.image, ocr_instance)
            if raw_results:
                tile_boxes = _parse_ocr_results(raw_results)
                normalized_boxes = tiling.normalize_coordinates(tile_boxes, tile)
                all_text_boxes.extend(normalized_boxes)

    # Re-detect skewed text regions
    skewed_boxes = tiling.find_skewed_boxes(all_text_boxes)
    for skewed_box in skewed_boxes:
        region_tile = tiling.create_region_tile(
            image, skewed_box, padding_ratio=2.0, min_size=960
        )
        raw_results = _ocr_single_tile(region_tile.image, ocr_instance)
        if raw_results:
            region_boxes = _parse_ocr_results(raw_results)
            normalized_boxes = tiling.normalize_coordinates(region_boxes, region_tile)
            all_text_boxes.extend(normalized_boxes)

    # Post-processing pipeline
    deduplicated = tiling.deduplicate(all_text_boxes)
    filtered = tiling.remove_contained_boxes(deduplicated)
    merged_overlap = tiling.merge_overlapping_text(filtered)
    merged = tiling.merge_lines_with_table_detection(image, merged_overlap)
    final = tiling.filter_numeric_only(merged)

    return final


def _draw_boxes(image: np.ndarray, text_boxes: list) -> np.ndarray:
    """Draw bounding boxes and ID on image for debugging."""
    if not text_boxes:
        return image
    debug_img = image.copy()
    for box in text_boxes:
        points = np.array(box.bounding_box.points).astype(np.int32)
        display_id = box.id[:8]
        cv2.polylines(debug_img, [points], True, (0, 255, 0), 2)
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_pos = (points[0][0], max(15, points[0][1] - 10))
        cv2.putText(debug_img, f"#{display_id}", text_pos, font, 0.6, (0, 0, 255), 2)
    return debug_img


# =============================================================================
# Main worker entry point (called from ProcessPoolExecutor)
# =============================================================================

def ocr_worker_process_image(image_bytes: bytes, lang: str) -> dict:
    """
    Top-level picklable function. Runs the ENTIRE OCR pipeline in a worker process.

    Input:  image_bytes (PNG/JPEG bytes) + lang (PaddleOCR language code)
    Output: dict with PageResult fields (natively picklable for cross-process return)
    """
    pid = os.getpid()
    logger.info(f"[Worker PID={pid}] Processing image ({len(image_bytes)} bytes, lang={lang})")

    # 1. Decode image from bytes
    image = Image.open(io.BytesIO(image_bytes))
    if image.mode == "RGBA":
        background = Image.new("RGB", image.size, (255, 255, 255))
        background.paste(image, mask=image.split()[3])
        image = background
    elif image.mode != "RGB":
        image = image.convert("RGB")

    image_array = np.array(image)
    image_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)

    original_height, original_width = image_bgr.shape[:2]

    # 2. Preprocess (DPI normalization + grayscale + denoise)
    preprocessor = _get_worker_preprocessor()
    processed = preprocessor.preprocess(image_bgr)

    processed_height, processed_width = processed.shape[:2]
    scale_x = original_width / processed_width
    scale_y = original_height / processed_height

    logger.info(
        f"[Worker PID={pid}] Image {processed_width}x{processed_height}, "
        f"scale=({scale_x:.2f}, {scale_y:.2f}), tiling..."
    )

    # 3. Run tiled OCR
    text_boxes = _process_with_tiling(processed, lang)

    # 4. Adjust coordinates back to original if image was scaled
    if scale_x != 1.0 or scale_y != 1.0:
        for box in text_boxes:
            box.bounding_box.x *= scale_x
            box.bounding_box.y *= scale_y
            box.bounding_box.width *= scale_x
            box.bounding_box.height *= scale_y
            box.bounding_box.points = [
                [p[0] * scale_x, p[1] * scale_y]
                for p in box.bounding_box.points
            ]

    # 5. Build full text
    full_text = "\n".join(box.text for box in text_boxes)

    # 6. Save debug image
    debug_base_dir = "imgs/detect"
    os.makedirs(debug_base_dir, exist_ok=True)

    debug_img = _draw_boxes(image_bgr, text_boxes)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    debug_path = os.path.join(debug_base_dir, f"ocr_{timestamp}.jpg")
    cv2.imwrite(debug_path, debug_img)

    logger.info(f"[Worker PID={pid}] Detected {len(text_boxes)} text boxes")

    # 7. Return as dict (all values are natively picklable)
    return {
        "page_number": 1,
        "text_boxes": [box.model_dump() for box in text_boxes],
        "full_text": full_text,
        "count": len(text_boxes),
        "width": original_width,
        "height": original_height,
        "debug_image_path": debug_path,
    }
