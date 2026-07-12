"""
OCR Service

Lightweight coordinator that delegates CPU-bound PaddleOCR work to a
ProcessPoolExecutor. The event loop is NEVER blocked - all OCR runs in
separate worker processes via loop.run_in_executor().

PaddleOCR models are loaded once per worker process (not per request).
"""

import asyncio
import logging
from concurrent.futures import ProcessPoolExecutor
from typing import List, Optional

import cv2

from app.core.setting import get_settings, normalize_language_code
from shared.schemas.drawing_translation import OCRResult, PageResult
from shared.services.ocr_services.ocr_worker import ocr_worker_process_image
from shared.services.ocr_services.pdf_service import (
    PDFService,
    detect_file_type,
    FileType,
    get_pdf_service,
)

logger = logging.getLogger(__name__)


class OCRService:
    """
    OCR Service - thin async coordinator.

    All heavy OCR work runs in ProcessPoolExecutor worker processes.
    This class only handles:
    - File type detection (image vs PDF)
    - PDF → page image conversion (lightweight, stays in main process)
    - Language parsing
    - Dispatching to worker pool via run_in_executor
    """

    def __init__(self):
        """Initialize OCR service (lightweight - no PaddleOCR loading)."""
        self.settings = get_settings()
        self._pdf_service = get_pdf_service()
        self._executor: Optional[ProcessPoolExecutor] = None

    def set_executor(self, executor: ProcessPoolExecutor) -> None:
        """Set the ProcessPoolExecutor (called during app lifespan startup)."""
        self._executor = executor

    def _parse_languages(self, lang_str: Optional[str]) -> str:
        """
        Parse language string like "jpn+eng" or "vie,eng".
        Returns the first valid PaddleOCR language code.
        """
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
    ) -> OCRResult:
        """
        Detect text from file content (image or PDF).
        Non-blocking - delegates OCR to worker processes.
        """
        file_type = detect_file_type(content)

        if file_type == FileType.PDF:
            return await self._process_pdf(content, lang=lang)
        elif file_type == FileType.IMAGE:
            return await self._process_image(content, lang=lang)
        else:
            logger.warning("Unknown file type, attempting as image")
            return await self._process_image(content, lang=lang)

    async def _process_image(
        self,
        image_bytes: bytes,
        lang: Optional[str] = None,
    ) -> OCRResult:
        """
        Process image bytes through OCR pipeline.
        Delegates to worker process - event loop stays free.
        """
        target_lang = self._parse_languages(lang)
        loop = asyncio.get_running_loop()

        page_data = await loop.run_in_executor(
            self._executor,
            ocr_worker_process_image,
            image_bytes,
            target_lang,
        )

        page_result = PageResult(**page_data)
        return OCRResult(source_type="image", total_pages=1, pages=[page_result])

    async def _process_pdf(
        self,
        pdf_bytes: bytes,
        lang: Optional[str] = None,
    ) -> OCRResult:
        """
        Process PDF through OCR pipeline.
        PDF rendering stays in main process (lightweight).
        Each page's OCR runs in worker process.
        """
        pdf_doc = self._pdf_service.convert_to_images(pdf_bytes)

        if pdf_doc.is_empty:
            return OCRResult(source_type="pdf", total_pages=0, pages=[])

        target_lang = self._parse_languages(lang)
        loop = asyncio.get_running_loop()
        pages: List[PageResult] = []

        for pdf_page in pdf_doc.pages:
            _, encoded = cv2.imencode(
                ".png", cv2.cvtColor(pdf_page.image, cv2.COLOR_RGB2BGR)
            )
            page_bytes = encoded.tobytes()

            page_data = await loop.run_in_executor(
                self._executor,
                ocr_worker_process_image,
                page_bytes,
                target_lang,
            )

            page_data["page_number"] = pdf_page.page_number
            pages.append(PageResult(**page_data))

        return OCRResult(
            source_type="pdf",
            total_pages=pdf_doc.total_pages,
            pages=pages,
        )

    async def detect_text_from_url(
        self,
        url: str,
        lang: Optional[str] = None,
        timeout: float = 30.0,
    ) -> OCRResult:
        """Detect text from file URL (image or PDF)."""
        import httpx

        async with httpx.AsyncClient() as client:
            response = await client.get(url, timeout=timeout, follow_redirects=True)
            response.raise_for_status()
            return await self.detect_text(response.content, lang=lang)


# Singleton instance
_ocr_service: Optional[OCRService] = None


def get_ocr_service() -> OCRService:
    """Get or create OCR service singleton."""
    global _ocr_service
    if _ocr_service is None:
        _ocr_service = OCRService()
    return _ocr_service
