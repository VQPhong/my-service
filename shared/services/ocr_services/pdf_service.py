"""
PDF Processing Service

Provides PDF to image conversion using pypdfium2.
Supports multi-page PDFs and automatic file type detection.
"""

import io
import logging
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple, Union

import numpy as np
import pypdfium2 as pdfium
from PIL import Image

logger = logging.getLogger(__name__)


# Magic bytes for file type detection
FILE_SIGNATURES = {
    b'%PDF': 'pdf',
    b'\x89PNG': 'png',
    b'\xff\xd8\xff': 'jpeg',
    b'GIF87a': 'gif',
    b'GIF89a': 'gif',
    b'BM': 'bmp',
    b'II*\x00': 'tiff',  # Little-endian TIFF
    b'MM\x00*': 'tiff',  # Big-endian TIFF
    b'RIFF': 'webp',     # Check for WEBP after RIFF
}


class FileType(str, Enum):
    """Detected file types."""
    PDF = "pdf"
    IMAGE = "image"
    UNKNOWN = "unknown"


@dataclass
class PDFPage:
    """Represents a single PDF page converted to image."""

    page_number: int
    image: np.ndarray
    width: int
    height: int
    original_width: float  # PDF units
    original_height: float  # PDF units


@dataclass
class PDFDocument:
    """Represents a processed PDF document."""

    pages: List[PDFPage]
    total_pages: int

    @property
    def is_empty(self) -> bool:
        return self.total_pages == 0


class PDFService:
    """
    PDF processing service using pypdfium2.

    Features:
    - Convert PDF pages to images
    - Configurable DPI for image quality
    - Multi-page support
    - Memory-efficient processing
    """

    DEFAULT_DPI = 300  # Good balance between quality and performance

    def __init__(self, dpi: int = DEFAULT_DPI):
        self.dpi = dpi
        self.scale = dpi / 72.0  # PDF uses 72 points per inch
        logger.info(f"PDFService initialized with DPI: {dpi}")

    def convert_to_images(
        self,
        pdf_bytes: bytes,
        pages: Optional[List[int]] = None,
        max_pages: Optional[int] = None
    ) -> PDFDocument:
        """
        Convert PDF to list of images.

        Args:
            pdf_bytes: Raw PDF file bytes
            pages: Specific page numbers to convert (1-indexed), None for all
            max_pages: Maximum number of pages to process

        Returns:
            PDFDocument with converted pages
        """
        pdf = pdfium.PdfDocument(pdf_bytes)
        total_pages = len(pdf)

        logger.info(f"Processing PDF with {total_pages} pages")

        if pages:
            page_indices = [p - 1 for p in pages if 0 < p <= total_pages]
        else:
            page_indices = list(range(total_pages))

        if max_pages and len(page_indices) > max_pages:
            page_indices = page_indices[:max_pages]
            logger.info(f"Limited to {max_pages} pages")

        converted_pages: List[PDFPage] = []

        for idx in page_indices:
            try:
                page = pdf[idx]

                width_pts, height_pts = page.get_size()

                bitmap = page.render(scale=self.scale)

                pil_image = bitmap.to_pil()

                if pil_image.mode == 'RGBA':
                    background = Image.new('RGB', pil_image.size, (255, 255, 255))
                    background.paste(pil_image, mask=pil_image.split()[3])
                    pil_image = background
                elif pil_image.mode != 'RGB':
                    pil_image = pil_image.convert('RGB')

                image_array = np.array(pil_image)

                pdf_page = PDFPage(
                    page_number=idx + 1,
                    image=image_array,
                    width=image_array.shape[1],
                    height=image_array.shape[0],
                    original_width=width_pts,
                    original_height=height_pts
                )

                converted_pages.append(pdf_page)
                logger.debug(f"Converted page {idx + 1}: {pdf_page.width}x{pdf_page.height}")

            except Exception as e:
                logger.error(f"Failed to convert page {idx + 1}: {e}")
                continue

        pdf.close()

        return PDFDocument(
            pages=converted_pages,
            total_pages=total_pages
        )

    def convert_single_page(
        self,
        pdf_bytes: bytes,
        page_number: int = 1
    ) -> Optional[np.ndarray]:
        """
        Convert a single PDF page to image.

        Args:
            pdf_bytes: Raw PDF file bytes
            page_number: Page number to convert (1-indexed)

        Returns:
            Image as numpy array, or None if failed
        """
        doc = self.convert_to_images(pdf_bytes, pages=[page_number])
        if doc.pages:
            return doc.pages[0].image
        return None


def detect_file_type(content: bytes) -> FileType:
    """
    Detect file type from content bytes using magic bytes.

    Args:
        content: File content bytes

    Returns:
        Detected FileType
    """
    if len(content) < 8:
        return FileType.UNKNOWN

    if content[:4] == b'%PDF':
        return FileType.PDF

    for signature, file_type in FILE_SIGNATURES.items():
        if file_type != 'pdf' and content.startswith(signature):
            return FileType.IMAGE

    # Additional check for WEBP (RIFF....WEBP)
    if content[:4] == b'RIFF' and content[8:12] == b'WEBP':
        return FileType.IMAGE

    return FileType.UNKNOWN


def is_pdf(content: bytes) -> bool:
    """Check if content is a PDF file."""
    return detect_file_type(content) == FileType.PDF


def is_image(content: bytes) -> bool:
    """Check if content is an image file."""
    return detect_file_type(content) == FileType.IMAGE


# Singleton instance
_pdf_service: Optional[PDFService] = None


def get_pdf_service(dpi: int = PDFService.DEFAULT_DPI) -> PDFService:
    """Get or create PDF service singleton."""
    global _pdf_service
    if _pdf_service is None or _pdf_service.dpi != dpi:
        _pdf_service = PDFService(dpi=dpi)
    return _pdf_service
