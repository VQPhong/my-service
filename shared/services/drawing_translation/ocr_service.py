"""
OCR Service

Async coordinator that delegates CPU-bound PaddleOCR work to a
ProcessPoolExecutor. The event loop is NEVER blocked.

PDF routing:
  - Vector pages (extractable text) → vector_pdf_service (no OCR needed)
  - Outlined/scan pages → render at high DPI → PaddleOCR
  - Mixed pages (vector + embedded images) → vector extract + full OCR dedup
"""

import asyncio
import logging
import time as _time_mod
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import List, Optional

import cv2
import numpy as np
import pypdfium2 as pdfium

from app.core.setting import get_settings, normalize_language_code
from ocr_core.schemas import OCRResult, PageResult, TextBox
from ocr_core.pdf_service import PDFService, detect_file_type, FileType, get_pdf_service
from ocr_core.gpu_manager import GPUManager
from ocr_core.bounded_executor import BoundedExecutor
from ocr_core.logging_config import metrics
from app.services.drawing_translation.vector_pdf_service import (
    is_vector_page, extract_char_spans, group_spans_to_textboxes,
    dedup_by_iou, calc_vector_coverage,
)
from app.services.drawing_translation.ocr_worker import process_image, worker_initializer

logger = logging.getLogger(__name__)


def _scale_text_boxes(text_boxes: list, ratio: float) -> list:
    """Scale bbox coordinates of raw text-box dicts by ratio (e.g. 300/450)."""
    scaled = []
    for tb in text_boxes:
        bb = dict(tb.get("bounding_box", {}))
        bb["x"] = bb.get("x", 0) * ratio
        bb["y"] = bb.get("y", 0) * ratio
        bb["width"] = bb.get("width", 0) * ratio
        bb["height"] = bb.get("height", 0) * ratio
        if "points" in bb:
            bb["points"] = [[p[0] * ratio, p[1] * ratio] for p in bb["points"]]
        scaled.append({**tb, "bounding_box": bb})
    return scaled


class OCRService:
    """
    Thin async coordinator.
    Dispatches OCR to ProcessPoolExecutor via run_in_executor.
    """

    def __init__(self):
        self.settings = get_settings()
        self._pdf_service = get_pdf_service()
        self._executor: Optional[ProcessPoolExecutor] = None
        self._worker_settings: dict = {}
        self._in_flight = 0
        self._gpu_manager: Optional[GPUManager] = None
        self._bounded_executor: Optional[BoundedExecutor] = None

    def set_executor(self, executor: ProcessPoolExecutor, worker_settings: dict = None) -> None:
        """Set the ProcessPoolExecutor (called during app startup or hot-swap on scale).

        Also propagates the new executor to BoundedExecutor so its reference
        doesn't become stale - otherwise submit_gpu/submit_cpu would keep calling
        the shut-down executor and raise 'cannot schedule new futures after shutdown'.
        """
        self._executor = executor
        if worker_settings:
            self._worker_settings = worker_settings
        if self._bounded_executor is not None:
            self._bounded_executor.set_executor(executor)

    def set_gpu_manager(self, gpu_manager: GPUManager) -> None:
        """Set GPUManager for circuit breaker + backpressure (called during app startup)."""
        self._gpu_manager = gpu_manager

    def set_bounded_executor(self, bounded_executor: BoundedExecutor) -> None:
        """Set BoundedExecutor - single source of truth for queue."""
        self._bounded_executor = bounded_executor

    def _recreate_executor(self) -> ProcessPoolExecutor:
        """Recreate ProcessPoolExecutor after a worker crash."""
        logger.warning("[OCR] Recreating ProcessPoolExecutor after BrokenProcessPool")
        try:
            if self._executor:
                self._executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        self._executor = ProcessPoolExecutor(
            max_workers=self.settings.ocr_max_workers,
            initializer=worker_initializer,
            initargs=(self._worker_settings,),
        )
        # Propagate hot-swap to bounded executor so its reference stays fresh.
        if self._bounded_executor is not None:
            self._bounded_executor.set_executor(self._executor)
        logger.info("[OCR] ProcessPoolExecutor recreated successfully")
        return self._executor

    async def _run_in_executor(self, *args):
        """Run function in executor with auto-recovery on BrokenProcessPool."""
        self._in_flight += 1
        loop = asyncio.get_running_loop()
        try:
            result = await loop.run_in_executor(self._executor, *args)
            return result
        except BrokenProcessPool:
            logger.error("[OCR] BrokenProcessPool detected - recreating executor and retrying")
            self._recreate_executor()
            return await loop.run_in_executor(self._executor, *args)
        finally:
            self._in_flight -= 1

    def _parse_languages(self, lang_str: Optional[str]) -> str:
        if not lang_str:
            return self.settings.primary_input_language

        delimiters = ["+", ","]
        parts = [lang_str]
        for d in delimiters:
            new_parts = []
            for p in parts:
                new_parts.extend(p.split(d))
            parts = new_parts

        parts = [p.strip() for p in parts if p.strip()]
        if not parts:
            return self.settings.primary_input_language

        return normalize_language_code(parts[0])

    async def detect_text(
        self,
        content: bytes,
        lang: Optional[str] = None,
        job_id: str = "unknown",
    ) -> OCRResult:
        """Detect text from file content (image or PDF). Non-blocking."""
        file_type = detect_file_type(content)
        logger.info(f"[OCR Job {job_id}] detect_text: type={file_type}, size={len(content)}")

        if file_type == FileType.PDF:
            return await self._process_pdf(content, lang=lang, job_id=job_id)
        elif file_type == FileType.IMAGE:
            return await self._process_image(content, lang=lang, job_id=job_id)
        else:
            logger.warning(f"[OCR Job {job_id}] Unknown file type, attempting as image")
            return await self._process_image(content, lang=lang, job_id=job_id)

    _OCR_PAGE_TIMEOUT = 600  # 10 minutes max per page

    async def _dispatch_ocr(
        self,
        image_bytes: bytes,
        target_lang: str,
        job_id: str,
        request_id: Optional[str] = None,
    ) -> dict:
        """Dispatch OCR through GPUManager (if available) or directly to executor.

        GPUManager provides: backpressure (429), circuit breaker, idempotency, stats.
        """
        start = _time_mod.monotonic()

        async def _gpu_fn(_task):
            if self._bounded_executor:
                return await asyncio.wait_for(
                    self._bounded_executor.submit_gpu(process_image, image_bytes, target_lang, job_id),
                    timeout=self._OCR_PAGE_TIMEOUT,
                )
            return await asyncio.wait_for(
                self._run_in_executor(process_image, image_bytes, target_lang, job_id),
                timeout=self._OCR_PAGE_TIMEOUT,
            )

        async def _cpu_fn(_task):
            if self._bounded_executor:
                return await asyncio.wait_for(
                    self._bounded_executor.submit_cpu(process_image, image_bytes, target_lang, job_id),
                    timeout=self._OCR_PAGE_TIMEOUT,
                )
            return await asyncio.wait_for(
                self._run_in_executor(process_image, image_bytes, target_lang, job_id),
                timeout=self._OCR_PAGE_TIMEOUT,
            )

        if self._gpu_manager:
            result = await self._gpu_manager.run(
                gpu_fn=_gpu_fn,
                cpu_fn=_cpu_fn,
                task=None,
                request_id=request_id,
            )
        else:
            result = await _gpu_fn(None)

        latency = _time_mod.monotonic() - start
        metrics.record_latency(latency)
        if self._gpu_manager and self._gpu_manager.state == "AVAILABLE":
            metrics.gpu_used += 1
        else:
            metrics.cpu_fallback += 1

        return result

    async def _process_image(
        self,
        image_bytes: bytes,
        lang: Optional[str] = None,
        job_id: str = "unknown",
    ) -> OCRResult:
        target_lang = self._parse_languages(lang)

        page_data = await self._dispatch_ocr(
            image_bytes, target_lang, job_id, request_id=job_id
        )

        page_result = PageResult(**page_data)
        return OCRResult(source_type="image", total_pages=1, pages=[page_result])

    async def _process_pdf(
        self,
        pdf_bytes: bytes,
        lang: Optional[str] = None,
        job_id: str = "unknown",
    ) -> OCRResult:
        """
        Per-page PDF routing:
        - Vector page → extract text directly (fast, accurate)
        - Mixed page  → vector extract + full OCR + dedup by IoU
        - OCR page    → render at high DPI + PaddleOCR
        """
        settings = self.settings
        target_lang = self._parse_languages(lang)

        try:
            pdf = pdfium.PdfDocument(pdf_bytes)
        except Exception as pdf_err:
            logger.error(f"Failed to open PDF: {pdf_err}. Falling back to image-based OCR.")
            # Fallback: render PDF as image using pdf_service and OCR that
            try:
                pdf_svc = self._pdf_service
                pdf_doc = pdf_svc.convert_to_images(pdf_bytes, max_pages=10)
                all_pages = []
                target_lang = self._parse_languages(lang)
                for pg in pdf_doc.pages:
                    page_bytes = self._encode_image(pg.image)
                    page_data = await self._dispatch_ocr(
                        page_bytes, target_lang, job_id,
                        request_id=f"{job_id}_fallback_p{pg.page_number}",
                    )
                    page_result = PageResult(**page_data)
                    page_result.page_number = pg.page_number
                    all_pages.append(page_result)
                return OCRResult(source_type="pdf", total_pages=len(all_pages), pages=all_pages)
            except Exception as fallback_err:
                raise RuntimeError(f"PDF parse failed ({pdf_err}) and image fallback also failed ({fallback_err})")

        total_pages = len(pdf)

        if total_pages == 0:
            pdf.close()
            return OCRResult(source_type="pdf", total_pages=0, pages=[])

        pages: List[PageResult] = []
        default_scale = PDFService.DEFAULT_DPI / 72.0

        try:
            for idx in range(total_pages):
                page = pdf[idx]
                page_w_pt, page_h_pt = page.get_size()
                page_w_px = int(page_w_pt * default_scale)
                page_h_px = int(page_h_pt * default_scale)

                if is_vector_page(
                    page,
                    default_scale,
                    settings.pdf_vector_min_chars,
                    settings.pdf_vector_min_avg_font_size,
                ):
                    # ── VECTOR BRANCH ──
                    logger.info(f"PDF page {idx + 1}: vector branch")
                    spans = extract_char_spans(page, default_scale)
                    vector_boxes = group_spans_to_textboxes(
                        spans, page_w_px, page_h_px
                    )
                    method = "vector"
                    merged_boxes = vector_boxes

                    if self._pdf_service.has_embedded_image(pdf, idx):
                        # Mixed: vector text + embedded images → full OCR + dedup
                        logger.info(f"PDF page {idx + 1}: embedded image detected, running OCR dedup")
                        img = self._pdf_service.render_single_page(pdf, idx)
                        page_bytes = self._encode_image(img)
                        ocr_data = await self._dispatch_ocr(
                            page_bytes, target_lang, job_id,
                            request_id=f"{job_id}_mixed_p{idx+1}",
                        )
                        ocr_boxes = [TextBox(**tb) for tb in ocr_data.get("text_boxes", [])]
                        merged_boxes = dedup_by_iou(
                            vector_boxes, ocr_boxes, settings.pdf_vector_dedup_iou
                        )
                        method = "vector+ocr_dedup"
                    else:
                        coverage = calc_vector_coverage(
                            vector_boxes, page_w_px, page_h_px
                        )
                        if coverage < settings.pdf_vector_coverage_threshold:
                            # Low coverage: mask extracted areas, OCR remaining
                            logger.info(
                                f"PDF page {idx + 1}: coverage={coverage:.2f}, running masked OCR fallback"
                            )
                            masked_img = self._pdf_service.render_page_with_mask(
                                pdf, idx, vector_boxes
                            )
                            page_bytes = self._encode_image(masked_img)
                            ocr_data = await self._dispatch_ocr(
                                page_bytes, target_lang, job_id,
                                request_id=f"{job_id}_masked_p{idx+1}",
                            )
                            ocr_boxes = [TextBox(**tb) for tb in ocr_data.get("text_boxes", [])]
                            merged_boxes = vector_boxes + ocr_boxes
                            method = "vector+ocr_fallback"
                        else:
                            logger.info(
                                f"PDF page {idx + 1}: coverage={coverage:.2f}, skipping OCR fallback"
                            )

                    full_text = " ".join(tb.text for tb in merged_boxes if tb.text)
                    page_result = PageResult(
                        page_number=idx + 1,
                        text_boxes=merged_boxes,
                        full_text=full_text,
                        count=len(merged_boxes),
                        width=page_w_px,
                        height=page_h_px,
                        processing_method=method,
                    )

                else:
                    # ── OCR BRANCH (outlined / scan) ──
                    logger.info(
                        f"PDF page {idx + 1}: OCR branch (dpi={settings.pdf_outlined_dpi})"
                    )
                    img = self._pdf_service.render_single_page(
                        pdf, idx, dpi=settings.pdf_outlined_dpi
                    )
                    page_bytes = self._encode_image(img)
                    ocr_data = await self._dispatch_ocr(
                        page_bytes, target_lang, job_id,
                        request_id=f"{job_id}_ocr_p{idx+1}",
                    )
                    ocr_data["page_number"] = idx + 1

                    # OCR ran on a pdf_outlined_dpi image; sourceImageBase64 is
                    # always rendered at DEFAULT_DPI.  Rescale coords to match.
                    if settings.pdf_outlined_dpi != PDFService.DEFAULT_DPI:
                        ratio = PDFService.DEFAULT_DPI / settings.pdf_outlined_dpi
                        ocr_data["text_boxes"] = _scale_text_boxes(
                            ocr_data.get("text_boxes", []), ratio
                        )
                        if ocr_data.get("width"):
                            ocr_data["width"] = int(ocr_data["width"] * ratio)
                        if ocr_data.get("height"):
                            ocr_data["height"] = int(ocr_data["height"] * ratio)

                    page_result = PageResult(**ocr_data)

                pages.append(page_result)

        finally:
            pdf.close()

        # Ensure correct page order (safe for future parallel processing)
        pages.sort(key=lambda p: p.page_number)

        return OCRResult(
            source_type="pdf",
            total_pages=total_pages,
            pages=pages,
        )

    def _encode_image(self, img: np.ndarray) -> bytes:
        """Encode a numpy RGB array to PNG bytes for ProcessPoolExecutor."""
        _, encoded = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        return encoded.tobytes()


_ocr_service: Optional[OCRService] = None


def get_ocr_service() -> OCRService:
    global _ocr_service
    if _ocr_service is None:
        _ocr_service = OCRService()
    return _ocr_service
