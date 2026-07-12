"""
Pydantic Schemas for OCR API Request/Response Models.
"""

import uuid
from typing import List, Optional

from pydantic import BaseModel, Field


# =============================================================================
# Response Models
# =============================================================================

class BoundingBox(BaseModel):
    """Bounding box for detected text region."""
    
    x: float = Field(..., description="X coordinate of top-left corner")
    y: float = Field(..., description="Y coordinate of top-left corner")
    width: float = Field(..., description="Width of bounding box")
    height: float = Field(..., description="Height of bounding box")
    points: List[List[float]] = Field(
        ..., 
        description="Four corner points [top-left, top-right, bottom-right, bottom-left]"
    )
    rotation_angle: float = Field(
        default=0.0,
        description="Rotation angle of text in degrees"
    )


class TextBox(BaseModel):
    """Single detected text box with text and confidence."""
    
    id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique identifier for this text box"
    )
    text: str = Field(..., description="Recognized text content")
    confidence: float = Field(..., ge=0, le=1, description="Recognition confidence score")
    bounding_box: BoundingBox = Field(..., description="Location of text in image")
    cell_id: Optional[str] = Field(
        default=None,
        description="Cell identifier if this text box belongs to a table cell"
    )
    source: str = Field(default="ocr", description="'vector' | 'ocr'")


class PageResult(BaseModel):
    """OCR result for a single page (image or PDF page)."""
    
    page_number: int = Field(..., description="Page number (1-indexed)")
    text_boxes: List[TextBox] = Field(
        default_factory=list,
        description="List of detected text boxes on this page"
    )
    full_text: str = Field("", description="All detected text on this page concatenated")
    count: int = Field(0, description="Number of text boxes detected on this page")
    width: Optional[int] = Field(None, description="Page width in pixels")
    height: Optional[int] = Field(None, description="Page height in pixels")
    processing_method: str = Field(
        default="ocr",
        description="'ocr' | 'vector' | 'vector+ocr_fallback' | 'vector+ocr_dedup'"
    )


class OCRResult(BaseModel):
    """
    Complete OCR processing result.
    
    Supports both single images and multi-page PDFs.
    """
    
    source_type: str = Field(
        ...,
        description="Type of source file: 'image' or 'pdf'"
    )
    total_pages: int = Field(
        default=1,
        description="Total number of pages processed"
    )
    pages: List[PageResult] = Field(
        default_factory=list,
        description="OCR results for each page"
    )
    
    # Convenience properties
    @property
    def all_text_boxes(self) -> List[TextBox]:
        """Get all text boxes from all pages."""
        boxes = []
        for page in self.pages:
            boxes.extend(page.text_boxes)
        return boxes
    
    @property
    def total_text_boxes(self) -> int:
        """Get total count of text boxes across all pages."""
        return sum(page.count for page in self.pages)
    
    @property
    def full_text(self) -> str:
        """Get concatenated text from all pages."""
        return "\n\n".join(
            f"--- Page {page.page_number} ---\n{page.full_text}"
            for page in self.pages
            if page.full_text
        )


