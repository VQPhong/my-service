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
        """
        Initialize PDF service.
        
        Args:
            dpi: Resolution for rendering PDF pages (default: 300)
        """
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
        
        # Determine which pages to process
        if pages:
            # Convert to 0-indexed and validate
            page_indices = [p - 1 for p in pages if 0 < p <= total_pages]
        else:
            page_indices = list(range(total_pages))
        
        # Apply max_pages limit
        if max_pages and len(page_indices) > max_pages:
            page_indices = page_indices[:max_pages]
            logger.info(f"Limited to {max_pages} pages")
        
        # Convert pages
        converted_pages: List[PDFPage] = []
        
        for idx in page_indices:
            try:
                page = pdf[idx]
                
                # Get original dimensions
                width_pts, height_pts = page.get_size()
                
                # Render to bitmap
                bitmap = page.render(scale=self.scale)
                
                # Convert to numpy array (RGBA format)
                pil_image = bitmap.to_pil()
                
                # Convert to RGB if RGBA
                if pil_image.mode == 'RGBA':
                    # Create white background
                    background = Image.new('RGB', pil_image.size, (255, 255, 255))
                    background.paste(pil_image, mask=pil_image.split()[3])
                    pil_image = background
                elif pil_image.mode != 'RGB':
                    pil_image = pil_image.convert('RGB')
                
                # Convert to numpy array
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

    def render_single_page(
        self,
        pdf: pdfium.PdfDocument,
        page_idx: int,
        dpi: Optional[int] = None,
    ) -> np.ndarray:
        """
        Render a single PDF page to a numpy RGB array.

        Args:
            pdf: Already-opened PdfDocument (not closed by this method)
            page_idx: 0-indexed page number
            dpi: Override DPI (defaults to self.dpi)

        Returns:
            RGB image as numpy array
        """
        scale = (dpi or self.dpi) / 72.0
        page = pdf[page_idx]
        bitmap = page.render(scale=scale)
        pil_image = bitmap.to_pil()

        if pil_image.mode == 'RGBA':
            background = Image.new('RGB', pil_image.size, (255, 255, 255))
            background.paste(pil_image, mask=pil_image.split()[3])
            pil_image = background
        elif pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')

        return np.array(pil_image)

    def render_page_with_mask(
        self,
        pdf: pdfium.PdfDocument,
        page_idx: int,
        vector_boxes: list,
        dpi: Optional[int] = None,
    ) -> np.ndarray:
        """
        Render page then white-out regions already captured by vector extraction.
        Used to run OCR only on remaining (image/scan) areas.

        Args:
            pdf: Already-opened PdfDocument
            page_idx: 0-indexed page number
            vector_boxes: List[TextBox] from vector_pdf_service
            dpi: Override DPI

        Returns:
            RGB image with vector text regions masked (white)
        """
        image = self.render_single_page(pdf, page_idx, dpi)
        h, w = image.shape[:2]

        for tb in vector_boxes:
            bb = tb.bounding_box
            x0 = max(0, int(bb.x) - 2)
            y0 = max(0, int(bb.y) - 2)
            x1 = min(w, int(bb.x + bb.width) + 2)
            y1 = min(h, int(bb.y + bb.height) + 2)
            image[y0:y1, x0:x1] = 255  # white out

        return image

    def has_embedded_image(
        self,
        pdf: pdfium.PdfDocument,
        page_idx: int,
    ) -> bool:
        """
        Check if a PDF page contains embedded image objects.
        Pages with embedded images need full OCR + dedup instead of just masking.

        Returns True conservatively on any failure.
        """
        try:
            page = pdf[page_idx]
            for obj in page.get_objects():
                if obj.type == pdfium.PdfObjType.IMAGE:
                    return True
            return False
        except Exception as e:
            logger.debug(f"has_embedded_image check failed (page {page_idx}): {e}")
            return True  # conservative fallback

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
    
    # Check PDF signature
    if content[:4] == b'%PDF':
        return FileType.PDF
    
    # Check image signatures
    for signature, file_type in FILE_SIGNATURES.items():
        if file_type != 'pdf' and content.startswith(signature):
            return FileType.IMAGE
    
    # Additional check for WEBP (RIFF....WEBP)
    if content[:4] == b'RIFF' and content[8:12] == b'WEBP':
        return FileType.IMAGE
    
    return FileType.UNKNOWN


# Singleton instance
_pdf_service: Optional[PDFService] = None


def get_pdf_service(dpi: int = PDFService.DEFAULT_DPI) -> PDFService:
    """Get or create PDF service singleton."""
    global _pdf_service
    if _pdf_service is None or _pdf_service.dpi != dpi:
        _pdf_service = PDFService(dpi=dpi)
    return _pdf_service

