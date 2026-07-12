"""
OCR Worker Module

Top-level picklable functions for ProcessPoolExecutor.
Each worker process loads OCREngine once at init via ocr_core shared library.

CRITICAL: mp.set_start_method("spawn") must be called before
ProcessPoolExecutor creation. CUDA + fork = undefined behavior.
"""

import io
import logging
import os
import uuid
from typing import List

# Must be set before PaddleOCR import to suppress debug logs
os.environ["PPOCR_LOG_LEVEL"] = "WARNING"

import cv2
import numpy as np
from PIL import Image

from ocr_core.ocr_engine import OCREngine
from ocr_core.preprocess_profile import GenericProfile, PreprocessingLevel, get_generic_profile
from ocr_core.schemas import BoundingBox, TextBox
from ocr_core.tiling_service import TilingService, TILE_LARGE, TILE_SMALL

logger = logging.getLogger(__name__)

# =============================================================================
# Process-local globals (each worker process has its own copy)
# =============================================================================
_engine: OCREngine = None
_settings: dict = {}
_tiling_service: TilingService = None
_preprocessor: GenericProfile = None
_task_count = 0


# =============================================================================
# Worker lifecycle (called once per worker process at start)
# =============================================================================

def worker_initializer(settings_dict: dict) -> None:
    """Called ONCE when each worker process starts.

    Creates OCREngine + warms up with test images to avoid cold start spike.
    """
    global _settings, _engine, _tiling_service, _preprocessor
    _settings = settings_dict

    # Configure logging for worker process
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    for name in ("ppocr", "ppocr.utils", "ppocr.utils.logging", "paddle", "paddle.fluid"):
        logging.getLogger(name).setLevel(logging.WARNING)
    os.environ["PPOCR_LOG_LEVEL"] = "WARNING"

    pid = os.getpid()
    logger.info(f"[Worker PID={pid}] Initializing with ocr_core.OCREngine")

    # Create engine
    _engine = OCREngine(
        use_gpu=settings_dict.get("ocr_use_gpu", False),
        det_model_dir=settings_dict.get("ocr_det_model_dir"),
        rec_model_dir=settings_dict.get("ocr_rec_model_dir"),
        cls_model_dir=settings_dict.get("ocr_cls_model_dir"),
    )

    # Warmup: pre-load models + run test inferences
    primary_lang = settings_dict.get("primary_input_language")
    if primary_lang:
        test_images = [
            np.zeros((64, 200, 3), dtype=np.uint8),
            np.zeros((512, 512, 3), dtype=np.uint8),
            np.zeros((2048, 1024, 3), dtype=np.uint8),
        ]
        _engine.warmup([primary_lang], test_images)

    _tiling_service = TilingService()
    _preprocessor = get_generic_profile(PreprocessingLevel.STANDARD)

    logger.info(f"[Worker PID={pid}] Ready (engine={_engine.ENGINE_VERSION})")


# =============================================================================
# OCR helper functions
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


_MIN_CONFIDENCE = 0.5
_MIN_TEXT_LEN = 1
_MIN_BBOX_AREA = 50
_MAX_ASPECT_RATIO = 15.0


def _parse_ocr_results(raw_results: list) -> list:
    """Parse raw PaddleOCR results into TextBox objects, filtering false positives."""
    text_boxes = []
    for line in raw_results:
        bbox_points = line[0]
        text, confidence = line[1]

        if confidence < _MIN_CONFIDENCE:
            continue
        stripped = text.strip()
        if len(stripped) < _MIN_TEXT_LEN:
            continue

        points = [[float(p[0]), float(p[1])] for p in bbox_points]
        x_coords = [p[0] for p in points]
        y_coords = [p[1] for p in points]
        rotation = _calculate_rotation_angle(points)

        bb_width = max(x_coords) - min(x_coords)
        bb_height = max(y_coords) - min(y_coords)

        if bb_width * bb_height < _MIN_BBOX_AREA:
            continue
        if bb_width > 0 and bb_height > 0:
            aspect = max(bb_width, bb_height) / min(bb_width, bb_height)
            if aspect > _MAX_ASPECT_RATIO and len(stripped) <= 2:
                continue

        if abs(rotation) < 5 and bb_width > 0 and bb_height / bb_width > 2.0:
            rotation = -90.0

        bbox = BoundingBox(
            x=min(x_coords), y=min(y_coords),
            width=bb_width, height=bb_height,
            points=points, rotation_angle=rotation,
        )
        text_boxes.append(TextBox(
            id=str(uuid.uuid4()),
            text=text, confidence=float(confidence),
            bounding_box=bbox,
        ))
    return text_boxes


def _process_with_tiling(image: np.ndarray, lang: str) -> list:
    """Tiled OCR pipeline using ocr_core.OCREngine."""
    tile_configs = [TILE_LARGE, TILE_SMALL]
    all_text_boxes = []
    h, w = image.shape[:2]
    logger.info(f"[Worker PID={os.getpid()}] Tiling: image={w}x{h}")

    for tile_config in tile_configs:
        tiles = _tiling_service.cut_tiles(image, tile_config)
        for tile in tiles:
            raw_results = _engine.run(tile.image, lang)
            if raw_results:
                tile_boxes = _parse_ocr_results(raw_results)
                normalized_boxes = _tiling_service.normalize_coordinates(tile_boxes, tile)
                all_text_boxes.extend(normalized_boxes)

    skewed_boxes = _tiling_service.find_skewed_boxes(all_text_boxes)
    for skewed_box in skewed_boxes:
        region_tile = _tiling_service.create_region_tile(
            image, skewed_box, padding_ratio=2.0, min_size=960
        )
        raw_results = _engine.run(region_tile.image, lang)
        if raw_results:
            region_boxes = _parse_ocr_results(raw_results)
            normalized_boxes = _tiling_service.normalize_coordinates(region_boxes, region_tile)
            all_text_boxes.extend(normalized_boxes)

    deduplicated = _tiling_service.deduplicate(all_text_boxes)
    filtered = _tiling_service.remove_contained_boxes(deduplicated)
    merged_overlap = _tiling_service.merge_overlapping_text(filtered)
    merged = _tiling_service.merge_lines_with_table_detection(image, merged_overlap)
    final = _tiling_service.filter_numeric_only(merged)

    logger.info(
        f"[Worker PID={os.getpid()}] Pipeline: raw={len(all_text_boxes)} -> dedup={len(deduplicated)} -> final={len(final)}"
    )
    return final


# =============================================================================
# Main entry point (called by ProcessPoolExecutor)
# =============================================================================

def _cleanup_memory():
    """Force Python to release memory back to OS after processing."""
    import gc
    gc.collect()
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except (OSError, AttributeError):
        pass


def process_image(image_bytes: bytes, lang: str, job_id: str = "unknown") -> dict:
    """
    Top-level picklable function. Runs full OCR pipeline in a worker process.
    Returns dict (natively picklable for cross-process return).
    """
    global _task_count
    import time as _time
    _start = _time.monotonic()
    device = "GPU" if _settings.get("ocr_use_gpu") else "CPU"
    logger.info(
        f"[Worker PID={os.getpid()}] [Job {job_id}] START ({device}, lang={lang}, {len(image_bytes)} bytes)"
    )

    # 1. Decode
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

    # 2. Preprocess via ocr_core GenericProfile
    processed = _preprocessor.run(image_bgr)
    processed_height, processed_width = processed.shape[:2]
    scale_x = original_width / processed_width
    scale_y = original_height / processed_height

    # 3. Tiled OCR via ocr_core.OCREngine
    text_boxes = _process_with_tiling(processed, lang)

    # 4. Scale back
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

    full_text = "\n".join(box.text for box in text_boxes)

    result = {
        "page_number": 1,
        "text_boxes": [box.model_dump() for box in text_boxes],
        "full_text": full_text,
        "count": len(text_boxes),
        "width": original_width,
        "height": original_height,
    }

    del image, image_array, image_bgr, processed, text_boxes

    _task_count += 1
    _elapsed = _time.monotonic() - _start
    logger.info(
        f"[Worker PID={os.getpid()}] [Job {job_id}] DONE {result['count']} boxes, "
        f"{original_width}x{original_height}, {_elapsed:.1f}s (task #{_task_count})"
    )

    _cleanup_memory()
    return result
