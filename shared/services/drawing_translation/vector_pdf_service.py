"""
Vector PDF Service

Extracts text directly from vector/native PDF pages using pypdfium2's
text extraction API. Avoids OCR entirely for pages that already contain
extractable, well-encoded text.

Pipeline:
  is_vector_page()          - detect if page has usable embedded text
  extract_char_spans()      - get per-character spans with pixel coords
  group_spans_to_textboxes() - group chars into word/phrase-level TextBox
  calc_vector_coverage()    - estimate how much text area was captured
  dedup_by_iou()            - merge vector + OCR results, prefer vector
"""

import logging
import uuid
from dataclasses import dataclass
from typing import List, Optional

import pypdfium2 as pdfium

from ocr_core.schemas import BoundingBox, TextBox

logger = logging.getLogger(__name__)

# Unicode Private Use Area - often indicates symbolic/garbled font encoding
_PUA_START = 0xE000
_PUA_END = 0xF8FF


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class CharSpan:
    """Single character extracted from a PDF page, in pixel coordinates."""
    char: str
    x0: float
    y0: float
    x1: float
    y1: float
    font_size: float   # approximate, in PDF points (char box height)
    is_vertical: bool  # True when char height > char width * 1.5


# =============================================================================
# Page Detection
# =============================================================================

def is_vector_page(
    page: pdfium.PdfPage,
    scale: float,
    min_chars: int = 15,
    min_avg_font_size: float = 6.0,
) -> bool:
    """
    Return True if page has sufficient, well-encoded extractable text.

    Checks:
    1. Minimum character count
    2. Minimum average font size (filters out watermarks / tiny annotations)
    3. Garbage encoding ratio < 30% (filters symbolic/PUA font abuse)
    """
    try:
        textpage = page.get_textpage()
        n_chars = textpage.count_chars()

        if n_chars < min_chars:
            logger.debug(f"is_vector_page: only {n_chars} chars (min={min_chars})")
            return False

        # Sample up to 20 evenly-spaced chars to estimate avg font size
        sample_indices = _sample_indices(n_chars, 20)
        heights = []
        for i in sample_indices:
            try:
                box = textpage.get_charbox(i)
                h = abs(box.y1 - box.y0)
                if h > 0:
                    heights.append(h)
            except Exception:
                continue

        if heights:
            avg_font_size = sum(heights) / len(heights)
            if avg_font_size < min_avg_font_size:
                logger.debug(f"is_vector_page: avg_font_size={avg_font_size:.1f}pt < {min_avg_font_size}pt")
                return False

        # Validate encoding - check for garbage chars
        text = textpage.get_text_range(0, n_chars)
        if text:
            garbage_count = sum(
                1 for c in text
                if ord(c) < 32 or _PUA_START <= ord(c) <= _PUA_END
            )
            garbage_ratio = garbage_count / len(text)
            if garbage_ratio > 0.3:
                logger.debug(f"is_vector_page: garbage_ratio={garbage_ratio:.2f} > 0.3, likely symbolic font")
                return False

        logger.debug(f"is_vector_page: True ({n_chars} chars, avg_font≈{avg_font_size if heights else '?'}pt)")
        return True

    except Exception as e:
        logger.warning(f"is_vector_page check failed: {e}")
        return False


def _sample_indices(n: int, count: int) -> List[int]:
    """Return up to `count` evenly-spaced indices in [0, n)."""
    if n <= count:
        return list(range(n))
    step = n / count
    return [int(i * step) for i in range(count)]


# =============================================================================
# Character Extraction
# =============================================================================

def extract_char_spans(page: pdfium.PdfPage, scale: float) -> List[CharSpan]:
    """
    Extract all characters from a PDF page as pixel-coordinate CharSpans.

    Coordinate transform:
      get_charbox() returns UNROTATED PDF coords (origin bottom-left, y-up).
      page.get_size()  returns DISPLAY dims (after /Rotate is applied).
      page.render()    renders in DISPLAY orientation (matches get_size()).

      Transforms for each /Rotate value (CW degrees):
        0°:   px = x*s,       py = (ph - y)*s
        90°:  px = y*s,       py = x*s
        180°: px = (pw - x)*s, py = y*s
        270°: px = (pw - y)*s, py = (ph - x)*s
      where pw, ph = page.get_size() (display dimensions).
    """
    spans: List[CharSpan] = []
    try:
        pw, ph = page.get_size()   # display dims after rotation
        try:
            rotation = page.get_rotation()   # 0 / 90 / 180 / 270 (CW degrees)
        except Exception:
            rotation = 0

        textpage = page.get_textpage()
        n = textpage.count_chars()
        if n == 0:
            return spans

        text = textpage.get_text_range(0, n)

        for i in range(n):
            ch = text[i] if i < len(text) else ""
            if not ch or ch in ("\r", "\n", "\t"):
                continue
            try:
                box = textpage.get_charbox(i)
                x0 = min(box.x0, box.x1)
                x1 = max(box.x0, box.x1)
                y0 = min(box.y0, box.y1)   # PDF lower y (from bottom)
                y1 = max(box.y0, box.y1)   # PDF upper y

                # Map unrotated PDF point coords → display pixel coords
                if rotation == 0:
                    px0 = x0 * scale
                    py0 = (ph - y1) * scale
                    px1 = x1 * scale
                    py1 = (ph - y0) * scale
                    font_size = y1 - y0       # char height in PDF pts
                elif rotation == 90:
                    px0 = y0 * scale
                    py0 = x0 * scale
                    px1 = y1 * scale
                    py1 = x1 * scale
                    font_size = x1 - x0       # x-span becomes visual height
                elif rotation == 180:
                    px0 = (pw - x1) * scale
                    py0 = y0 * scale
                    px1 = (pw - x0) * scale
                    py1 = y1 * scale
                    font_size = y1 - y0
                elif rotation == 270:
                    px0 = (pw - y1) * scale
                    py0 = x0 * scale
                    px1 = (pw - y0) * scale
                    py1 = x1 * scale
                    font_size = x1 - x0
                else:
                    # Unsupported rotation - fall back to 0
                    px0 = x0 * scale
                    py0 = (ph - y1) * scale
                    px1 = x1 * scale
                    py1 = (ph - y0) * scale
                    font_size = y1 - y0

                w = abs(px1 - px0)
                h = abs(py1 - py0)

                if w <= 0 and h <= 0:
                    continue

                is_vertical = h > w * 1.5 if w > 0 else True

                spans.append(CharSpan(
                    char=ch,
                    x0=min(px0, px1), y0=min(py0, py1),
                    x1=max(px0, px1), y1=max(py0, py1),
                    font_size=max(font_size, 1.0),
                    is_vertical=is_vertical,
                ))
            except Exception:
                continue

    except Exception as e:
        logger.warning(f"extract_char_spans failed: {e}")

    return spans


# =============================================================================
# Grouping: chars → TextBox
# =============================================================================

def group_spans_to_textboxes(
    spans: List[CharSpan],
    page_w: int,
    page_h: int,
) -> List[TextBox]:
    """
    Group character-level CharSpans into word/phrase-level TextBoxes.

    Two separate passes:
    - Horizontal text: group by y_bucket then adjacent x
    - Vertical text (Japanese kanji columns): group by x_bucket then adjacent y
    """
    if not spans:
        return []

    h_spans = [s for s in spans if not s.is_vertical]
    v_spans = [s for s in spans if s.is_vertical]

    boxes: List[TextBox] = []
    boxes.extend(_group_horizontal(h_spans))
    boxes.extend(_group_vertical(v_spans))

    # Sort reading order: top-to-bottom, left-to-right
    boxes.sort(key=lambda tb: (tb.bounding_box.y, tb.bounding_box.x))
    return boxes


def _group_horizontal(spans: List[CharSpan]) -> List[TextBox]:
    if not spans:
        return []

    # Sort by line bucket, then x position
    def sort_key(s: CharSpan):
        y_center = (s.y0 + s.y1) / 2
        bucket = int(y_center / max(s.font_size * 0.6, 1))
        return (bucket, s.x0)

    spans = sorted(spans, key=sort_key)

    groups: List[List[CharSpan]] = []
    current: List[CharSpan] = [spans[0]]

    for s in spans[1:]:
        prev = current[-1]
        prev_y_center = (prev.y0 + prev.y1) / 2
        s_y_center = (s.y0 + s.y1) / 2
        font_size = max(prev.font_size, s.font_size)

        same_line = abs(prev_y_center - s_y_center) < font_size * 0.6
        x_gap = s.x0 - prev.x1
        adjacent = x_gap < font_size * 1.5

        if same_line and adjacent:
            current.append(s)
        else:
            groups.append(current)
            current = [s]
    groups.append(current)

    return [_group_to_textbox(g) for g in groups if _group_has_content(g)]


def _group_vertical(spans: List[CharSpan]) -> List[TextBox]:
    if not spans:
        return []

    # Sort by column bucket (x), then y position (top-to-bottom)
    def sort_key(s: CharSpan):
        x_center = (s.x0 + s.x1) / 2
        bucket = int(x_center / max(s.font_size * 0.6, 1))
        return (bucket, s.y0)

    spans = sorted(spans, key=sort_key)

    groups: List[List[CharSpan]] = []
    current: List[CharSpan] = [spans[0]]

    for s in spans[1:]:
        prev = current[-1]
        prev_x_center = (prev.x0 + prev.x1) / 2
        s_x_center = (s.x0 + s.x1) / 2
        font_size = max(prev.font_size, s.font_size)

        same_col = abs(prev_x_center - s_x_center) < font_size * 0.6
        y_gap = s.y0 - prev.y1
        adjacent = y_gap < font_size * 1.5

        if same_col and adjacent:
            current.append(s)
        else:
            groups.append(current)
            current = [s]
    groups.append(current)

    return [_group_to_textbox(g) for g in groups if _group_has_content(g)]


def _group_has_content(group: List[CharSpan]) -> bool:
    text = "".join(s.char for s in group).strip()
    return len(text) > 0


def _group_to_textbox(group: List[CharSpan]) -> TextBox:
    text = "".join(s.char for s in group).strip()
    x0 = min(s.x0 for s in group)
    y0 = min(s.y0 for s in group)
    x1 = max(s.x1 for s in group)
    y1 = max(s.y1 for s in group)
    w = max(x1 - x0, 1.0)
    h = max(y1 - y0, 1.0)

    bbox = BoundingBox(
        x=x0, y=y0,
        width=w, height=h,
        points=[
            [x0, y0], [x1, y0],
            [x1, y1], [x0, y1],
        ],
        rotation_angle=0.0,
    )
    return TextBox(
        id=str(uuid.uuid4()),
        text=text,
        confidence=1.0,
        bounding_box=bbox,
        source="vector",
    )


# =============================================================================
# Coverage Estimation
# =============================================================================

def calc_vector_coverage(text_boxes: List[TextBox], page_w: int, page_h: int) -> float:
    """
    Estimate fraction of page's text area already captured by vector extraction.

    Uses text bbox area vs 5% of page area as baseline (technical drawings
    are mostly graphics, not text). Returns value in [0, 1].
    """
    if not text_boxes:
        return 0.0
    total_bbox_area = sum(
        tb.bounding_box.width * tb.bounding_box.height
        for tb in text_boxes
    )
    # Baseline: assume text occupies ~5% of page
    baseline = page_w * page_h * 0.05
    return min(total_bbox_area / max(baseline, 1.0), 1.0)


# =============================================================================
# Dedup: Vector + OCR merge for mixed pages
# =============================================================================

def dedup_by_iou(
    vector_boxes: List[TextBox],
    ocr_boxes: List[TextBox],
    threshold: float = 0.3,
) -> List[TextBox]:
    """
    Merge vector and OCR TextBoxes, preferring vector for overlapping regions.

    For each OCR box: if IoU with any vector box > threshold → drop it
    (the vector text is more accurate). Remaining OCR boxes come from
    embedded image regions not covered by vector extraction.
    """
    filtered_ocr = [
        ocr for ocr in ocr_boxes
        if all(
            _iou(ocr.bounding_box, v.bounding_box) <= threshold
            for v in vector_boxes
        )
    ]

    result = list(vector_boxes) + filtered_ocr
    result.sort(key=lambda tb: (tb.bounding_box.y, tb.bounding_box.x))
    return result


def _iou(a: BoundingBox, b: BoundingBox) -> float:
    ix0 = max(a.x, b.x)
    iy0 = max(a.y, b.y)
    ix1 = min(a.x + a.width, b.x + b.width)
    iy1 = min(a.y + a.height, b.y + b.height)

    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0

    inter = (ix1 - ix0) * (iy1 - iy0)
    union = a.width * a.height + b.width * b.height - inter
    return inter / union if union > 0 else 0.0
