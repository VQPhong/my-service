"""
BOM OCR Worker - spawn-safe, picklable functions for ProcessPoolExecutor.

Replaces EasyOCR with PaddleOCR via ocr_core.OCREngine.
Post-processing pipeline reused from bom_ocr_service.py (engine-agnostic).

Pattern: same as ocr_worker.py - process-local globals, top-level functions.
"""

import logging
import time as _time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from ocr_core.ocr_engine import OCREngine
from ocr_core.preprocess_profile import BomProfile

logger = logging.getLogger(__name__)

# ── Process-local globals (initialized once per worker) ──────────────
_engine: Optional[OCREngine] = None
_task_count: int = 0


def bom_worker_initializer(settings_dict: dict) -> None:
    """Called once per worker process at creation. Loads OCREngine + warmup."""
    global _engine

    use_gpu = settings_dict.get("ocr_use_gpu", False)
    _engine = OCREngine(
        use_gpu=use_gpu,
        det_model_dir=settings_dict.get("ocr_det_model_dir", ""),
        rec_model_dir=settings_dict.get("ocr_rec_model_dir", ""),
        cls_model_dir=settings_dict.get("ocr_cls_model_dir", ""),
    )

    # Warmup with real text images - covers det + cls + rec stages
    warmup_imgs = _create_warmup_images()
    _engine.warmup(["en"], warmup_imgs)

    # Set OCR backend so bom_ocr_service post-processing uses PaddleOCR
    from shared.services.bom_extractor.bom_ocr_service import set_ocr_backend
    set_ocr_backend(_paddle_readtext)

    logger.info(
        "[BOM_WORKER] initialized PID=%d gpu=%s",
        __import__("os").getpid(), use_gpu,
    )


def _paddle_readtext(image: np.ndarray) -> list:
    """OCR backend using PaddleOCR - same signature as EasyOCR readtext."""
    if _engine is None:
        raise RuntimeError("OCREngine not initialized in worker")
    raw = _engine.run(image, lang="en")
    return paddle_to_bom_tuples(raw)


def _create_warmup_images() -> list:
    """Create test images with real text to force full PaddleOCR init."""
    imgs = []
    # Dense text
    img1 = np.ones((512, 512, 3), dtype=np.uint8) * 255
    for i in range(8):
        cv2.putText(img1, f"MSTB-{i*100} WARMUP", (10, 40 + i * 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    imgs.append(img1)
    # Small font
    img2 = np.ones((128, 400, 3), dtype=np.uint8) * 255
    cv2.putText(img2, "1-1827864-6 ABC", (5, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    imgs.append(img2)
    # Blank (PaddleOCR has separate branch)
    imgs.append(np.ones((256, 256, 3), dtype=np.uint8) * 255)
    # Noisy low-contrast
    noise = np.random.randint(200, 240, (256, 256, 3), dtype=np.uint8)
    cv2.putText(noise, "NOISY TEXT", (20, 128),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
    imgs.append(noise)
    return imgs


def paddle_to_bom_tuples(paddle_result: list) -> List[Tuple]:
    """Convert PaddleOCR output to BOM tuple format: (bbox_4pts, text, confidence).

    PaddleOCR format:
        [
            [bbox_4pts, (text, confidence)],   # item 1
            [bbox_4pts, (text, confidence)],   # item 2
            ...
        ]
    Where bbox_4pts = [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]

    Returns: List[(bbox_4pts_int, text, confidence)]
    """
    if not paddle_result:
        return []

    tuples = []
    for item in paddle_result:
        if item is None or not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        try:
            bbox_raw = item[0]   # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            text_info = item[1]  # (text, confidence)

            if not isinstance(text_info, (tuple, list)) or len(text_info) < 2:
                continue

            text = str(text_info[0])
            confidence = float(text_info[1])

            # Convert bbox points to int
            if not isinstance(bbox_raw, (list, tuple)) or len(bbox_raw) != 4:
                continue

            bbox_int = []
            for pt in bbox_raw:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    bbox_int.append([int(pt[0]), int(pt[1])])
                else:
                    break

            if len(bbox_int) == 4:
                tuples.append((bbox_int, text, confidence))
        except (IndexError, TypeError, ValueError):
            continue

    return tuples


def process_bom_image(
    image_bytes: bytes,
    job_id: str = "unknown",
    deadline_ts: Optional[float] = None,
) -> dict:
    """Process a single BOM image - runs in worker process.

    1. Decode image
    2. BomProfile preprocessing (Canny+Hough wire detect)
    3. Tiling + PaddleOCR
    4. Post-processing pipeline (reused from bom_ocr_service)
    5. Return BOM tuples

    Args:
        image_bytes: Raw image bytes (PNG/JPG)
        job_id: Trace ID for logging
        deadline_ts: Unix timestamp deadline (None = no deadline)

    Returns:
        dict with "results" (list of tuples), "text_height", "metadata"
    """
    global _engine, _task_count

    if _engine is None:
        raise RuntimeError("BOM worker not initialized - call bom_worker_initializer first")

    _task_count += 1
    t0 = _time.monotonic()

    # Deadline check
    if deadline_ts and _time.time() > deadline_ts:
        return {"results": [], "text_height": 0, "metadata": {"error": "deadline_exceeded"}}

    # 1. Decode
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return {"results": [], "text_height": 0, "metadata": {"error": "decode_failed"}}

    H, W = img.shape[:2]

    # 2. BomProfile preprocessing (creates new instance per task - no state leak)
    profile = BomProfile()
    preprocessed, meta = profile.run_with_metadata(img)
    text_height = meta["text_height"]

    pH, pW = preprocessed.shape[:2]
    scale_x = pW / W
    scale_y = pH / H

    # Deadline check mid-pipeline
    if deadline_ts and _time.time() > deadline_ts:
        return {"results": [], "text_height": text_height,
                "metadata": {"error": "deadline_exceeded_after_preprocess"}}

    # 3. Tiling + OCR
    from shared.services.bom_extractor.bom_ocr_service import (
        _generate_tiles, _offset_bbox,
        TILE_THRESHOLD,
    )

    all_results = []

    if max(pH, pW) <= TILE_THRESHOLD:
        # Small image - direct OCR
        raw = _engine.run(preprocessed, lang="en")
        all_results = paddle_to_bom_tuples(raw)
        # Scale back to original coords
        if scale_x != 1.0 or scale_y != 1.0:
            all_results = [
                ([[int(pt[0] / scale_x), int(pt[1] / scale_y)] for pt in bbox], text, conf)
                for bbox, text, conf in all_results
            ]
    else:
        # Large image - tile-by-tile
        tiles = _generate_tiles(preprocessed)
        for tile, x_off, y_off in tiles:
            if deadline_ts and _time.time() > deadline_ts:
                logger.warning("[BOM_WORKER] deadline hit during tiling, returning partial")
                break
            raw = _engine.run(tile, lang="en")
            tile_tuples = paddle_to_bom_tuples(raw)
            for bbox, text, conf in tile_tuples:
                mapped = _offset_bbox(bbox, x_off, y_off)
                if scale_x != 1.0 or scale_y != 1.0:
                    mapped = [[int(pt[0] / scale_x), int(pt[1] / scale_y)] for pt in mapped]
                all_results.append((mapped, text, conf))

    # 4. Post-processing pipeline (reused from bom_ocr_service - engine-agnostic)
    from shared.services.bom_extractor.bom_ocr_service import (
        _dedup_ocr_results,
        _split_multiline_bbox,
        _containment_dedup,
        _split_compound_texts,
        _split_merged_part_numbers,
        _merge_adjacent_fragments,
        _final_sanity_filter,
    )

    results = _dedup_ocr_results(all_results)
    results = _split_multiline_bbox(results, text_height, preprocessed)
    results = _dedup_ocr_results(results)
    results = _containment_dedup(results)
    results = _split_compound_texts(results)
    results = _split_merged_part_numbers(results)
    results = _merge_adjacent_fragments(results, text_height=text_height)
    results = _dedup_ocr_results(results)
    results = _final_sanity_filter(results, text_height)

    # Cleanup
    del img, preprocessed
    import gc
    gc.collect()

    latency = _time.monotonic() - t0
    logger.info(
        "[BOM_WORKER] job=%s done: %d results, latency=%.1fs, image=%dx%d, text_height=%d",
        job_id, len(results), latency, W, H, text_height,
    )

    return {
        "results": results,  # List[(bbox_4pts, text, confidence)]
        "text_height": text_height,
        "metadata": {
            "latency_s": round(latency, 2),
            "preprocess_ms": meta["preprocess_ms"],
            "image_size": [W, H],
            "task_count": _task_count,
        },
    }
