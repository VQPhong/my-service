"""
Tiling Service

Provides tile-based image processing for large images.
Supports cutting tiles with overlap, coordinate normalization, and deduplication.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from difflib import SequenceMatcher

import cv2
import numpy as np

from app.schemas.drawing_translation import TextBox, BoundingBox

logger = logging.getLogger(__name__)

# Regex pattern for numeric-only or technical expressions (numbers, operators, units)
NUMERIC_PATTERN = re.compile(
    r'^[\d\s\.\,\+\-\*\/\=\(\)\%\Â°\Â±Ã—Ã·â‰¤â‰¥<>]+$'
)


@dataclass
class TileConfig:
    """Configuration for tile cutting."""
    size: int = 640
    overlap: int = 80
    
    @property
    def stride(self) -> int:
        """Effective stride between tiles."""
        return self.size - self.overlap


@dataclass
class Tile:
    """Represents a single tile from the original image."""
    image: np.ndarray
    x_offset: int  # Top-left X in original image
    y_offset: int  # Top-left Y in original image
    tile_width: int
    tile_height: int
    index: int = 0


# Preset tile configurations
TILE_SMALL = TileConfig(size=640, overlap=80)
TILE_LARGE = TileConfig(size=2560, overlap=320)


class TilingService:
    """
    Service for tile-based image processing.
    
    Features:
    - Cut large images into overlapping tiles
    - Normalize text box coordinates back to original image
    - Deduplicate overlapping detections using IoU + text similarity
    """
    
    def __init__(
        self,
        iou_threshold: float = 0.7,
        text_similarity_threshold: float = 0.9
    ):
        """
        Initialize tiling service.
        
        Args:
            iou_threshold: IoU threshold for considering boxes as duplicates
            text_similarity_threshold: Text similarity threshold for deduplication
        """
        self.iou_threshold = iou_threshold
        self.text_similarity_threshold = text_similarity_threshold
    
    def cut_tiles(
        self, 
        image: np.ndarray, 
        config: TileConfig
    ) -> List[Tile]:
        """
        Cut image into overlapping tiles.
        
        Args:
            image: Input image as numpy array
            config: Tile configuration (size, overlap)
            
        Returns:
            List of Tile objects
        """
        h, w = image.shape[:2]
        tiles = []
        tile_idx = 0
        
        stride = config.stride
        tile_size = config.size
        
        y = 0
        while y < h:
            x = 0
            while x < w:
                # Calculate actual tile bounds
                x_end = min(x + tile_size, w)
                y_end = min(y + tile_size, h)
                
                # Extract tile
                tile_img = image[y:y_end, x:x_end]
                
                # Pad if tile is smaller than expected (edge tiles)
                if tile_img.shape[0] < tile_size or tile_img.shape[1] < tile_size:
                    padded = np.ones((tile_size, tile_size) + tile_img.shape[2:], dtype=tile_img.dtype) * 255
                    padded[:tile_img.shape[0], :tile_img.shape[1]] = tile_img
                    tile_img = padded
                
                tile = Tile(
                    image=tile_img,
                    x_offset=x,
                    y_offset=y,
                    tile_width=x_end - x,
                    tile_height=y_end - y,
                    index=tile_idx
                )
                tiles.append(tile)
                tile_idx += 1
                
                # Move to next column
                x += stride
                if x >= w and x < w + stride - 1:
                    break
            
            # Move to next row
            y += stride
            if y >= h and y < h + stride - 1:
                break
        
        logger.info(f"Cut {len(tiles)} tiles @ {config.size}x{config.size} with overlap {config.overlap}")
        return tiles
    
    def find_skewed_boxes(self, text_boxes: List[TextBox]) -> List[TextBox]:
        """
        Find text boxes with skewed rotation (neither horizontal nor vertical).
        
        Returns:
            List of text boxes with unusual rotation angles
        """
        skewed = []
        for box in text_boxes:
            if self._is_skewed_text(box.bounding_box):
                skewed.append(box)
        
        if skewed:
            logger.info(f"Found {len(skewed)} skewed text boxes")
        
        return skewed
    
    def create_region_tile(
        self, 
        image: np.ndarray, 
        box: TextBox,
        padding_ratio: float = 1.5,
        min_size: int = 256
    ) -> Tile:
        """
        Create a tile around a specific text box region for re-detection.
        
        Args:
            image: Original image
            box: Text box to create tile around
            padding_ratio: How much padding to add around the box (1.5 = 50% extra on each side)
            min_size: Minimum tile size
            
        Returns:
            Tile object centered on the text box
        """
        h, w = image.shape[:2]
        bbox = box.bounding_box
        
        # Calculate region with padding
        box_w = bbox.width
        box_h = bbox.height
        
        # Add padding
        pad_w = int(box_w * (padding_ratio - 1) / 2)
        pad_h = int(box_h * (padding_ratio - 1) / 2)
        
        # Calculate tile bounds
        x_start = max(0, int(bbox.x) - pad_w)
        y_start = max(0, int(bbox.y) - pad_h)
        x_end = min(w, int(bbox.x + box_w) + pad_w)
        y_end = min(h, int(bbox.y + box_h) + pad_h)
        
        # Ensure minimum size
        tile_w = x_end - x_start
        tile_h = y_end - y_start
        
        if tile_w < min_size:
            extra = (min_size - tile_w) // 2
            x_start = max(0, x_start - extra)
            x_end = min(w, x_end + extra)
        
        if tile_h < min_size:
            extra = (min_size - tile_h) // 2
            y_start = max(0, y_start - extra)
            y_end = min(h, y_end + extra)
        
        # Extract tile image
        tile_img = image[y_start:y_end, x_start:x_end]
        
        return Tile(
            image=tile_img,
            x_offset=x_start,
            y_offset=y_start,
            tile_width=x_end - x_start,
            tile_height=y_end - y_start,
            index=-1  # Special index for region tiles
        )
    
    def normalize_coordinates(
        self, 
        text_boxes: List[TextBox], 
        tile: Tile
    ) -> List[TextBox]:
        """
        Transform text box coordinates from tile-local to global (original image).
        
        Args:
            text_boxes: List of text boxes with tile-local coordinates
            tile: The tile these boxes came from
            
        Returns:
            List of text boxes with global coordinates
        """
        normalized = []
        
        for box in text_boxes:
            # Transform bounding box
            new_points = [
                [p[0] + tile.x_offset, p[1] + tile.y_offset]
                for p in box.bounding_box.points
            ]
            
            new_bbox = BoundingBox(
                x=box.bounding_box.x + tile.x_offset,
                y=box.bounding_box.y + tile.y_offset,
                width=box.bounding_box.width,
                height=box.bounding_box.height,
                points=new_points,
                rotation_angle=box.bounding_box.rotation_angle
            )
            
            new_box = TextBox(
                id=box.id,
                text=box.text,
                confidence=box.confidence,
                bounding_box=new_bbox
            )
            normalized.append(new_box)
        
        return normalized
    
    def _calculate_iou(self, box1: BoundingBox, box2: BoundingBox) -> float:
        """
        Calculate Intersection over Union between two bounding boxes.
        """
        # Get rectangle coordinates
        x1_min, y1_min = box1.x, box1.y
        x1_max, y1_max = box1.x + box1.width, box1.y + box1.height
        
        x2_min, y2_min = box2.x, box2.y
        x2_max, y2_max = box2.x + box2.width, box2.y + box2.height
        
        # Calculate intersection
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        
        if inter_x_max <= inter_x_min or inter_y_max <= inter_y_min:
            return 0.0
        
        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        
        # Calculate union
        area1 = box1.width * box1.height
        area2 = box2.width * box2.height
        union_area = area1 + area2 - inter_area
        
        if union_area <= 0:
            return 0.0
        
        return inter_area / union_area
    
    @staticmethod
    def _normalize_for_compare(text: str) -> str:
        """Normalize fullwidth → halfwidth, strip spaces for fair comparison."""
        import unicodedata
        # NFKC normalizes fullwidth chars (Ｏ→O, ３→3, ー→ー etc.)
        normalized = unicodedata.normalize("NFKC", text)
        # Remove spaces, punctuation variations
        return normalized.strip().replace(" ", "").replace("　", "")

    def _text_similarity(self, text1: str, text2: str) -> float:
        """
        Calculate text similarity after normalizing fullwidth/halfwidth chars.
        """
        n1 = self._normalize_for_compare(text1)
        n2 = self._normalize_for_compare(text2)
        return SequenceMatcher(None, n1, n2).ratio()
    
    def _is_contained(
        self, 
        inner: BoundingBox, 
        outer: BoundingBox, 
        threshold: float = 0.85
    ) -> bool:
        """
        Check if inner box is mostly contained within outer box.
        
        Args:
            inner: The potentially contained box
            outer: The potentially containing box
            threshold: Minimum overlap ratio (inner area covered by outer)
            
        Returns:
            True if inner is mostly contained in outer
        """
        # Get rectangle coordinates
        inner_x_min, inner_y_min = inner.x, inner.y
        inner_x_max, inner_y_max = inner.x + inner.width, inner.y + inner.height
        
        outer_x_min, outer_y_min = outer.x, outer.y
        outer_x_max, outer_y_max = outer.x + outer.width, outer.y + outer.height
        
        # Calculate intersection
        inter_x_min = max(inner_x_min, outer_x_min)
        inter_y_min = max(inner_y_min, outer_y_min)
        inter_x_max = min(inner_x_max, outer_x_max)
        inter_y_max = min(inner_y_max, outer_y_max)
        
        if inter_x_max <= inter_x_min or inter_y_max <= inter_y_min:
            return False
        
        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        inner_area = inner.width * inner.height
        
        if inner_area <= 0:
            return False
        
        # Check how much of inner is covered by outer
        coverage = inter_area / inner_area
        return coverage >= threshold
    
    def remove_contained_boxes(
        self, 
        text_boxes: List[TextBox],
        containment_threshold: float = 0.85
    ) -> List[TextBox]:
        """
        Remove boxes that are mostly contained within larger boxes.
        
        When a smaller box is almost entirely inside a larger box,
        keep only the larger one (which likely has more complete text).
        
        Args:
            text_boxes: List of text boxes
            containment_threshold: Minimum overlap ratio to consider contained
            
        Returns:
            Filtered list with contained boxes removed
        """
        if not text_boxes or len(text_boxes) <= 1:
            return text_boxes
        
        # Sort by area (largest first)
        sorted_boxes = sorted(
            text_boxes,
            key=lambda b: b.bounding_box.width * b.bounding_box.height,
            reverse=True
        )
        
        kept = []
        removed_indices = set()
        
        for i, box in enumerate(sorted_boxes):
            if i in removed_indices:
                continue
            
            # Check if this box contains any smaller boxes
            for j in range(i + 1, len(sorted_boxes)):
                if j in removed_indices:
                    continue
                
                smaller = sorted_boxes[j]
                
                if self._is_contained(
                    smaller.bounding_box, 
                    box.bounding_box, 
                    containment_threshold
                ):
                    # Smaller box is contained - remove it
                    removed_indices.add(j)
            
            kept.append(box)
        
        logger.info(f"Remove contained: {len(text_boxes)} -> {len(kept)} boxes")
        return kept
    
    def filter_numeric_only(self, text_boxes: List[TextBox]) -> List[TextBox]:
        """
        Remove boxes that contain only numbers or technical expressions.
        
        Examples of filtered text:
        - "11.5+0.1"
        - "130"
        - "45.5"
        - "100Ã—200"
        
        Args:
            text_boxes: List of text boxes
            
        Returns:
            Filtered list without numeric-only boxes
        """
        if not text_boxes:
            return []
        
        kept = []
        removed_count = 0
        
        for box in text_boxes:
            text = box.text.strip()
            
            # Skip empty text
            if not text:
                removed_count += 1
                continue
            
            # Check if text matches numeric pattern
            if NUMERIC_PATTERN.match(text):
                removed_count += 1
                continue
            
            kept.append(box)
        
        if removed_count > 0:
            logger.info(f"Filter numeric: {len(text_boxes)} -> {len(kept)} boxes (removed {removed_count})")
        
        return kept
    
    def _has_x_overlap(
        self, 
        box1: BoundingBox, 
        box2: BoundingBox,
        min_overlap_ratio: float = 0.3
    ) -> bool:
        """
        Check if two boxes have X (horizontal) overlap.
        
        Args:
            box1, box2: Bounding boxes to compare
            min_overlap_ratio: Minimum overlap ratio to consider overlapping
            
        Returns:
            True if boxes overlap horizontally
        """
        x1_min, x1_max = box1.x, box1.x + box1.width
        x2_min, x2_max = box2.x, box2.x + box2.width
        
        overlap_start = max(x1_min, x2_min)
        overlap_end = min(x1_max, x2_max)
        
        if overlap_end <= overlap_start:
            return False
        
        overlap_width = overlap_end - overlap_start
        min_width = min(box1.width, box2.width)
        
        if min_width <= 0:
            return False
        
        return (overlap_width / min_width) >= min_overlap_ratio
    
    def _has_y_overlap(
        self, 
        box1: BoundingBox, 
        box2: BoundingBox,
        min_overlap_ratio: float = 0.5
    ) -> bool:
        """
        Check if two boxes have Y (vertical) overlap (same line).
        
        Args:
            box1, box2: Bounding boxes to compare
            min_overlap_ratio: Minimum overlap ratio to consider same line
            
        Returns:
            True if boxes overlap vertically (are on the same line)
        """
        y1_min, y1_max = box1.y, box1.y + box1.height
        y2_min, y2_max = box2.y, box2.y + box2.height
        
        overlap_start = max(y1_min, y2_min)
        overlap_end = min(y1_max, y2_max)
        
        if overlap_end <= overlap_start:
            return False
        
        overlap_height = overlap_end - overlap_start
        min_height = min(box1.height, box2.height)
        
        if min_height <= 0:
            return False
        
        return (overlap_height / min_height) >= min_overlap_ratio
    
    def _has_horizontal_overlap(
        self, 
        box1: BoundingBox, 
        box2: BoundingBox,
        min_overlap_ratio: float = 0.3
    ) -> bool:
        """
        Check if two HORIZONTAL boxes have overlap (on the same line and X overlapping).
        Only applies to horizontal text - returns False for vertical/skewed text.
        """
        # Both boxes must be horizontal text
        if not self._is_horizontal_text(box1) or not self._is_horizontal_text(box2):
            return False
        
        # Check rotation similarity
        if not self._has_similar_rotation(box1, box2, max_angle_diff=10.0):
            return False
        
        # Check Y overlap (same line) and X overlap
        return self._has_y_overlap(box1, box2, 0.5) and self._has_x_overlap(box1, box2, min_overlap_ratio)
    
    def _has_similar_rotation(
        self, 
        box1: BoundingBox, 
        box2: BoundingBox, 
        max_angle_diff: float = 10.0
    ) -> bool:
        """
        Check if two boxes have similar rotation angle.
        
        Args:
            box1, box2: Bounding boxes to compare
            max_angle_diff: Maximum allowed angle difference in degrees
            
        Returns:
            True if rotation angles are within max_angle_diff degrees
        """
        angle1 = box1.rotation_angle or 0.0
        angle2 = box2.rotation_angle or 0.0
        
        # Handle angle wrapping (e.g., -175 vs 175 should be close)
        diff = abs(angle1 - angle2)
        if diff > 180:
            diff = 360 - diff
        
        return diff <= max_angle_diff
    
    def _is_vertical_text(self, box: BoundingBox, threshold: float = 30.0) -> bool:
        """
        Check if text is vertical based on rotation angle AND aspect ratio.
        
        Uses two criteria:
        1. Rotation angle close to Â±90Â°
        2. Aspect ratio (height >> width) as backup when rotation is ~0
        
        Args:
            box: Bounding box to check
            threshold: Angle threshold to consider vertical (default Â±30Â° from 90)
            
        Returns:
            True if text is vertical
        """
        angle = box.rotation_angle or 0.0
        normalized_angle = abs(angle)
        
        # Normalize angle to 0-180 range
        while normalized_angle > 180:
            normalized_angle -= 180
        
        # Check if rotation angle indicates vertical
        if abs(normalized_angle - 90) <= threshold:
            return True
        
        # Backup: check aspect ratio (height > 2x width suggests vertical text)
        # This handles cases where rotation_angle is not set properly
        if box.width > 0 and box.height > 0:
            aspect_ratio = box.height / box.width
            # Vertical text typically has height >> width (aspect ratio > 2)
            if aspect_ratio > 2.0:
                return True
        
        return False
    
    def _is_horizontal_text(self, box: BoundingBox, threshold: float = 15.0) -> bool:
        """
        Check if text is horizontal based on rotation angle AND aspect ratio.
        
        Uses two criteria:
        1. Rotation angle close to 0Â° or 180Â°
        2. Aspect ratio (width >= height) as backup
        
        Args:
            box: Bounding box to check
            threshold: Angle threshold to consider horizontal (default Â±15Â° from 0)
            
        Returns:
            True if text is horizontal
        """
        angle = box.rotation_angle or 0.0
        normalized_angle = abs(angle)
        
        # Normalize angle to 0-180 range
        while normalized_angle > 180:
            normalized_angle -= 180
        
        # First check if it's detected as vertical
        if self._is_vertical_text(box, threshold=30.0):
            return False
        
        # Check if rotation angle indicates horizontal
        if normalized_angle <= threshold or abs(normalized_angle - 180) <= threshold:
            return True
        
        # Backup: check aspect ratio (width >= height suggests horizontal text)
        if box.width > 0 and box.height > 0:
            aspect_ratio = box.width / box.height
            # Horizontal text typically has width >= height (aspect ratio >= 1)
            if aspect_ratio >= 1.0:
                return True
        
        return False
    
    def _is_skewed_text(self, box: BoundingBox) -> bool:
        """
        Check if text is skewed (neither horizontal nor vertical).
        
        Returns:
            True if text has unusual angle (not ~0Â°, ~90Â°, ~180Â°)
        """
        return not self._is_horizontal_text(box) and not self._is_vertical_text(box)
    
    def _is_same_column(
        self, 
        box1: BoundingBox, 
        box2: BoundingBox, 
        x_tolerance_ratio: float = 0.5
    ) -> bool:
        """
        Check if two boxes are in the same column (for vertical text).
        Based on X overlap instead of Y overlap.
        
        Args:
            box1, box2: Bounding boxes to compare
            x_tolerance_ratio: How much horizontal overlap is needed
        """
        # First check rotation angle - must be similar and both vertical
        if not self._has_similar_rotation(box1, box2, max_angle_diff=10.0):
            return False
        
        if not self._is_vertical_text(box1) or not self._is_vertical_text(box2):
            return False
        
        # Get X ranges
        x1_min, x1_max = box1.x, box1.x + box1.width
        x2_min, x2_max = box2.x, box2.x + box2.width
        
        # Calculate overlap
        overlap_start = max(x1_min, x2_min)
        overlap_end = min(x1_max, x2_max)
        
        if overlap_end <= overlap_start:
            return False
        
        overlap_width = overlap_end - overlap_start
        min_width = min(box1.width, box2.width)
        
        if min_width <= 0:
            return False
        
        return (overlap_width / min_width) >= x_tolerance_ratio
    
    def _has_vertical_overlap(
        self, 
        box1: BoundingBox, 
        box2: BoundingBox,
        min_overlap_ratio: float = 0.3
    ) -> bool:
        """
        Check if two vertical text boxes have Y overlap (adjacent in column).
        """
        # Must be vertical and have similar rotation
        if not self._is_vertical_text(box1) or not self._is_vertical_text(box2):
            return False
        
        if not self._has_similar_rotation(box1, box2, max_angle_diff=10.0):
            return False
        
        # Check X overlap (same column)
        if not self._is_same_column(box1, box2, x_tolerance_ratio=0.3):
            return False
        
        # Check Y adjacency/overlap
        y1_min, y1_max = box1.y, box1.y + box1.height
        y2_min, y2_max = box2.y, box2.y + box2.height
        
        overlap_start = max(y1_min, y2_min)
        overlap_end = min(y1_max, y2_max)
        
        if overlap_end <= overlap_start:
            return False
        
        overlap_height = overlap_end - overlap_start
        min_height = min(box1.height, box2.height)
        
        if min_height <= 0:
            return False
        
        return (overlap_height / min_height) >= min_overlap_ratio
    
    def merge_overlapping_text(self, text_boxes: List[TextBox]) -> List[TextBox]:
        """
        Merge text boxes that overlap based on their orientation.
        
        - Horizontal text: merge based on X overlap (same line)
        - Vertical text: merge based on Y overlap (same column)
        
        Args:
            text_boxes: List of text boxes
            
        Returns:
            List with overlapping boxes merged
        """
        if not text_boxes or len(text_boxes) <= 1:
            return text_boxes
        
        # Separate horizontal and vertical text
        horizontal_boxes = [b for b in text_boxes if not self._is_vertical_text(b.bounding_box)]
        vertical_boxes = [b for b in text_boxes if self._is_vertical_text(b.bounding_box)]
        
        # Process horizontal boxes (merge by X overlap)
        merged_horizontal = self._merge_overlapping_horizontal(horizontal_boxes)
        
        # Process vertical boxes (merge by Y overlap)
        merged_vertical = self._merge_overlapping_vertical(vertical_boxes)
        
        merged = merged_horizontal + merged_vertical
        
        if len(merged) < len(text_boxes):
            logger.info(f"Merge overlapping: {len(text_boxes)} -> {len(merged)} boxes")
        
        return merged
    
    def _merge_overlapping_horizontal(self, text_boxes: List[TextBox]) -> List[TextBox]:
        """Merge horizontal text boxes based on X overlap."""
        if not text_boxes or len(text_boxes) <= 1:
            return text_boxes
        
        # Sort by X position
        sorted_boxes = sorted(text_boxes, key=lambda b: b.bounding_box.x)
        
        merged = []
        used = set()
        
        for i, box in enumerate(sorted_boxes):
            if i in used:
                continue
            
            group = [box]
            used.add(i)
            
            for j in range(i + 1, len(sorted_boxes)):
                if j in used:
                    continue
                
                other = sorted_boxes[j]
                
                # Check if overlapping with any box in the group (horizontal)
                overlaps_with_group = any(
                    self._has_horizontal_overlap(g.bounding_box, other.bounding_box)
                    for g in group
                )
                
                if overlaps_with_group:
                    group.append(other)
                    used.add(j)
            
            if len(group) == 1:
                merged.append(box)
            else:
                merged.append(self._merge_overlapping_group(group, is_vertical=False))
        
        return merged
    
    def _merge_overlapping_vertical(self, text_boxes: List[TextBox]) -> List[TextBox]:
        """Merge vertical text boxes based on Y overlap (same column)."""
        if not text_boxes or len(text_boxes) <= 1:
            return text_boxes
        
        # Sort by Y position (top to bottom)
        sorted_boxes = sorted(text_boxes, key=lambda b: b.bounding_box.y)
        
        merged = []
        used = set()
        
        for i, box in enumerate(sorted_boxes):
            if i in used:
                continue
            
            group = [box]
            used.add(i)
            
            for j in range(i + 1, len(sorted_boxes)):
                if j in used:
                    continue
                
                other = sorted_boxes[j]
                
                # Check if overlapping with any box in the group (vertical)
                overlaps_with_group = any(
                    self._has_vertical_overlap(g.bounding_box, other.bounding_box)
                    for g in group
                )
                
                if overlaps_with_group:
                    group.append(other)
                    used.add(j)
            
            if len(group) == 1:
                merged.append(box)
            else:
                merged.append(self._merge_overlapping_group(group, is_vertical=True))
        
        return merged
    
    def _merge_overlapping_group(self, boxes: List[TextBox], is_vertical: bool = False) -> TextBox:
        """
        Merge a group of overlapping text boxes.
        
        Strategy: 
        - Horizontal: Sort by X, combine left to right
        - Vertical: Sort by Y, combine top to bottom
        """
        import uuid
        
        if len(boxes) == 1:
            return boxes[0]
        
        # Sort based on text orientation
        if is_vertical:
            # Vertical text: sort by Y (top to bottom)
            sorted_boxes = sorted(boxes, key=lambda b: b.bounding_box.y)
        else:
            # Horizontal text: sort by X (left to right)
            sorted_boxes = sorted(boxes, key=lambda b: b.bounding_box.x)
        
        # Build merged text - try to avoid duplicating overlapping parts
        merged_text = sorted_boxes[0].text
        
        for box in sorted_boxes[1:]:
            new_text = box.text
            
            # Check if the end of merged_text overlaps with start of new_text
            best_overlap = 0
            for overlap_len in range(1, min(len(merged_text), len(new_text)) + 1):
                if merged_text[-overlap_len:] == new_text[:overlap_len]:
                    best_overlap = overlap_len
            
            if best_overlap > 0:
                # Append only the non-overlapping part
                merged_text += new_text[best_overlap:]
            else:
                # No overlap, just append with space
                merged_text += " " + new_text
        
        # Calculate merged bounding box
        all_x = []
        all_y = []
        
        for box in boxes:
            all_x.extend([box.bounding_box.x, box.bounding_box.x + box.bounding_box.width])
            all_y.extend([box.bounding_box.y, box.bounding_box.y + box.bounding_box.height])
        
        min_x, max_x = min(all_x), max(all_x)
        min_y, max_y = min(all_y), max(all_y)
        
        merged_points = [
            [min_x, min_y],
            [max_x, min_y],
            [max_x, max_y],
            [min_x, max_y]
        ]
        
        avg_confidence = sum(b.confidence for b in boxes) / len(boxes)
        
        merged_bbox = BoundingBox(
            x=min_x,
            y=min_y,
            width=max_x - min_x,
            height=max_y - min_y,
            points=merged_points,
            rotation_angle=sorted_boxes[0].bounding_box.rotation_angle
        )
        
        return TextBox(
            id=str(uuid.uuid4()),
            text=merged_text,
            confidence=avg_confidence,
            bounding_box=merged_bbox
        )
    
    def deduplicate(self, text_boxes: List[TextBox]) -> List[TextBox]:
        """
        Remove duplicate text boxes based on IoU, text similarity, and confidence.
        
        Uses 3 criteria:
        1. IoU > threshold (spatial overlap)
        2. Text similarity > threshold
        3. Keep the one with higher confidence
        
        Args:
            text_boxes: List of all text boxes (may contain duplicates)
            
        Returns:
            Deduplicated list of text boxes
        """
        if not text_boxes:
            return []
        
        # Sort by confidence (highest first)
        sorted_boxes = sorted(text_boxes, key=lambda x: x.confidence, reverse=True)
        
        kept = []
        removed_indices = set()
        
        for i, box in enumerate(sorted_boxes):
            if i in removed_indices:
                continue
            
            # Check against all other boxes
            for j in range(i + 1, len(sorted_boxes)):
                if j in removed_indices:
                    continue
                
                other = sorted_boxes[j]
                
                # Calculate IoU and text similarity
                iou = self._calculate_iou(box.bounding_box, other.bounding_box)
                similarity = self._text_similarity(box.text, other.text)

                if iou > 0.5 and similarity > 0.5:
                    # High spatial overlap - almost certainly same text from different tile
                    removed_indices.add(j)
                elif iou > self.iou_threshold and similarity > self.text_similarity_threshold:
                    # Classic duplicate: spatial overlap + same text
                    removed_indices.add(j)
                # NOTE: Removed nearby/similarity-only dedup - was deleting real
                # repeated text on technical drawings (e.g. 目標公差0.03 appears 3 times)
            
            kept.append(box)
        
        logger.info(f"Deduplication: {len(text_boxes)} -> {len(kept)} boxes")
        return kept
    
    def _is_nearby(self, b1: BoundingBox, b2: BoundingBox) -> bool:
        """
        Check if two boxes are nearby - could be ghost duplicates from tiling overlap.
        Uses max(box_size * 3, 200px) as proximity threshold to catch tile-boundary ghosts.
        Tile overlap is typically 80-160px, so ghosts appear within that range.
        """
        max_w = max(b1.width, b2.width)
        max_h = max(b1.height, b2.height)
        thresh_x = max(max_w * 3, 200)
        thresh_y = max(max_h * 5, 200)  # Y threshold larger: tiling creates vertical ghosts
        cx1, cy1 = b1.x + b1.width / 2, b1.y + b1.height / 2
        cx2, cy2 = b2.x + b2.width / 2, b2.y + b2.height / 2
        return abs(cx1 - cx2) < thresh_x and abs(cy1 - cy2) < thresh_y

    def _is_horizontally_adjacent(
        self, 
        box1: BoundingBox, 
        box2: BoundingBox, 
        max_gap_ratio: float = 2.0
    ) -> bool:
        """
        Check if box2 is horizontally adjacent (to the right of) box1.
        
        Args:
            box1, box2: Bounding boxes
            max_gap_ratio: Maximum gap as ratio of average char width
        """
        # box2 should be to the right of box1
        if box2.x < box1.x + box1.width * 0.5:
            return False
        
        # Calculate gap between boxes
        gap = box2.x - (box1.x + box1.width)
        
        # Estimate average character width
        avg_height = (box1.height + box2.height) / 2
        estimated_char_width = avg_height * 0.6  # Rough estimate
        
        # Allow gap up to max_gap_ratio * char_width
        max_gap = max_gap_ratio * estimated_char_width
        
        # Allow some overlap (for boxes that overlap slightly)
        return gap < max_gap and gap > -box1.width * 0.3
    
    def detect_lines(
        self,
        image: np.ndarray,
        min_length: int = 50,
        threshold: int = 80
    ) -> Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int, int, int]]]:
        """
        Detect horizontal and vertical lines in image using Hough transform.
        
        Args:
            image: Input image (BGR or grayscale)
            min_length: Minimum line length in pixels
            threshold: Hough accumulator threshold
            
        Returns:
            Tuple of (horizontal_lines, vertical_lines), each line as (x1, y1, x2, y2)
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Apply edge detection
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        
        # Detect lines
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi/180,
            threshold=threshold,
            minLineLength=min_length,
            maxLineGap=10
        )
        
        horizontal_lines = []
        vertical_lines = []
        
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                
                # Calculate angle
                angle = abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
                
                # Horizontal lines (angle close to 0 or 180)
                if angle < 10 or angle > 170:
                    horizontal_lines.append((x1, y1, x2, y2))
                # Vertical lines (angle close to 90)
                elif 80 < angle < 100:
                    vertical_lines.append((x1, y1, x2, y2))
        
        logger.debug(f"Detected {len(horizontal_lines)} horizontal, {len(vertical_lines)} vertical lines")
        return horizontal_lines, vertical_lines
    
    def _has_vertical_line_between(
        self,
        box1: BoundingBox,
        box2: BoundingBox,
        vertical_lines: List[Tuple[int, int, int, int]],
        tolerance: int = 10
    ) -> bool:
        """
        Check if there's a vertical line between two horizontally adjacent boxes.
        
        Args:
            box1: Left box
            box2: Right box (should be to the right)
            vertical_lines: List of vertical lines (x1, y1, x2, y2)
            tolerance: Pixel tolerance for line matching
            
        Returns:
            True if a vertical line separates the boxes
        """
        if not vertical_lines:
            return False
        
        # Get the gap region between boxes
        gap_left = box1.x + box1.width
        gap_right = box2.x
        
        # Y range of both boxes (overlap area)
        y_top = max(box1.y, box2.y)
        y_bottom = min(box1.y + box1.height, box2.y + box2.height)
        
        if y_bottom <= y_top:
            return False  # No Y overlap
        
        # Check if any vertical line passes through the gap
        for x1, y1, x2, y2 in vertical_lines:
            line_x = (x1 + x2) / 2  # Average X position
            line_y_top = min(y1, y2)
            line_y_bottom = max(y1, y2)
            
            # Check if line X is in the gap
            if gap_left - tolerance <= line_x <= gap_right + tolerance:
                # Check if line Y overlaps with box Y region
                if line_y_top <= y_bottom + tolerance and line_y_bottom >= y_top - tolerance:
                    return True
        
        return False
    
    def _has_horizontal_line_between(
        self,
        box1: BoundingBox,
        box2: BoundingBox,
        horizontal_lines: List[Tuple[int, int, int, int]],
        tolerance: int = 10
    ) -> bool:
        """
        Check if there's a horizontal line between two vertically adjacent boxes.
        
        Args:
            box1: Top box
            box2: Bottom box (should be below)
            horizontal_lines: List of horizontal lines (x1, y1, x2, y2)
            tolerance: Pixel tolerance for line matching
            
        Returns:
            True if a horizontal line separates the boxes
        """
        if not horizontal_lines:
            return False
        
        # Get the gap region between boxes
        gap_top = box1.y + box1.height
        gap_bottom = box2.y
        
        # X range of both boxes (overlap area)
        x_left = max(box1.x, box2.x)
        x_right = min(box1.x + box1.width, box2.x + box2.width)
        
        if x_right <= x_left:
            return False  # No X overlap
        
        # Check if any horizontal line passes through the gap
        for x1, y1, x2, y2 in horizontal_lines:
            line_y = (y1 + y2) / 2  # Average Y position
            line_x_left = min(x1, x2)
            line_x_right = max(x1, x2)
            
            # Check if line Y is in the gap
            if gap_top - tolerance <= line_y <= gap_bottom + tolerance:
                # Check if line X overlaps with box X region
                if line_x_left <= x_right + tolerance and line_x_right >= x_left - tolerance:
                    return True
        
        return False
    
    def merge_lines_with_table_detection(
        self, 
        image: np.ndarray,
        text_boxes: List[TextBox],
        y_tolerance_ratio: float = 0.5,
        max_gap_ratio: float = 3.0,
        min_line_length: int = 30
    ) -> List[TextBox]:
        """
        Merge text boxes on same line, but respect table lines.
        
        This version detects lines in the image first, then prevents
        merging across detected table lines.
        
        Args:
            image: Original image for line detection
            text_boxes: List of text boxes to merge
            y_tolerance_ratio: Y overlap ratio for same line
            max_gap_ratio: Max gap ratio for merge
            min_line_length: Min length for table line detection
            
        Returns:
            List of merged text boxes
        """
        if not text_boxes:
            return []
        
        if len(text_boxes) == 1:
            return text_boxes
        
        # Detect table lines
        h_lines, v_lines = self.detect_lines(image, min_length=min_line_length)
        
        logger.info(f"Table line detection: {len(h_lines)} horizontal, {len(v_lines)} vertical lines")
        
        # Separate by orientation
        horizontal_boxes = [b for b in text_boxes if self._is_horizontal_text(b.bounding_box)]
        vertical_boxes = [b for b in text_boxes if self._is_vertical_text(b.bounding_box)]
        skewed_boxes = [b for b in text_boxes if self._is_skewed_text(b.bounding_box)]
        
        # Merge horizontal boxes (with vertical line detection)
        merged_horizontal = self._merge_lines_horizontal_with_lines(
            horizontal_boxes, y_tolerance_ratio, max_gap_ratio, v_lines
        )
        
        # Merge vertical boxes (with horizontal line detection)
        merged_vertical = self._merge_lines_vertical_with_lines(
            vertical_boxes, max_gap_ratio, h_lines
        )
        
        # Combine all results
        result = merged_horizontal + merged_vertical + skewed_boxes
        
        logger.info(f"Line merge (table-aware): {len(text_boxes)} -> {len(result)} boxes")
        return result
    
    def _merge_lines_horizontal_with_lines(
        self, 
        text_boxes: List[TextBox],
        y_tolerance_ratio: float,
        max_gap_ratio: float,
        vertical_lines: List[Tuple[int, int, int, int]]
    ) -> List[TextBox]:
        """Merge horizontal text boxes, but don't merge across vertical lines."""
        if not text_boxes or len(text_boxes) <= 1:
            return text_boxes
        
        # Sort by Y first, then X
        sorted_boxes = sorted(
            text_boxes, 
            key=lambda b: (b.bounding_box.y, b.bounding_box.x)
        )
        
        # Group boxes into lines (based on Y overlap)
        lines: List[List[TextBox]] = []
        used = set()
        
        for i, box in enumerate(sorted_boxes):
            if i in used:
                continue
            
            current_line = [box]
            used.add(i)
            
            for j in range(i + 1, len(sorted_boxes)):
                if j in used:
                    continue
                
                other = sorted_boxes[j]
                
                if (self._has_similar_rotation(box.bounding_box, other.bounding_box, 10.0) and
                    self._has_y_overlap(box.bounding_box, other.bounding_box, y_tolerance_ratio)):
                    current_line.append(other)
                    used.add(j)
            
            lines.append(current_line)
        
        # For each line, merge adjacent boxes (but not across vertical lines)
        merged_boxes: List[TextBox] = []
        
        for line in lines:
            if len(line) == 1:
                merged_boxes.append(line[0])
                continue
            
            # Sort by X position
            line_sorted = sorted(line, key=lambda b: b.bounding_box.x)
            
            # Merge adjacent boxes
            current_group = [line_sorted[0]]
            
            for box in line_sorted[1:]:
                last_box = current_group[-1]
                
                # Check if horizontally adjacent AND no line between
                is_adjacent = self._is_horizontally_adjacent(
                    last_box.bounding_box, box.bounding_box, max_gap_ratio
                )
                has_line = self._has_vertical_line_between(
                    last_box.bounding_box, box.bounding_box, vertical_lines
                )
                
                if is_adjacent and not has_line:
                    current_group.append(box)
                else:
                    merged_boxes.append(self._merge_box_group(current_group))
                    current_group = [box]
            
            merged_boxes.append(self._merge_box_group(current_group))
        
        return merged_boxes
    
    def _merge_lines_vertical_with_lines(
        self, 
        text_boxes: List[TextBox],
        max_gap_ratio: float,
        horizontal_lines: List[Tuple[int, int, int, int]]
    ) -> List[TextBox]:
        """Merge vertical text boxes, but don't merge across horizontal lines."""
        if not text_boxes or len(text_boxes) <= 1:
            return text_boxes
        
        # Sort by X first, then Y
        sorted_boxes = sorted(
            text_boxes, 
            key=lambda b: (b.bounding_box.x, b.bounding_box.y)
        )
        
        # Group boxes into columns (based on X overlap)
        columns: List[List[TextBox]] = []
        used = set()
        
        for i, box in enumerate(sorted_boxes):
            if i in used:
                continue
            
            current_column = [box]
            used.add(i)
            
            for j in range(i + 1, len(sorted_boxes)):
                if j in used:
                    continue
                
                other = sorted_boxes[j]
                
                if (self._has_similar_rotation(box.bounding_box, other.bounding_box, 10.0) and
                    self._has_x_overlap(box.bounding_box, other.bounding_box, 0.3)):
                    current_column.append(other)
                    used.add(j)
            
            columns.append(current_column)
        
        # For each column, merge adjacent boxes (but not across horizontal lines)
        merged_boxes: List[TextBox] = []
        
        for column in columns:
            if len(column) == 1:
                merged_boxes.append(column[0])
                continue
            
            # Sort by Y position
            column_sorted = sorted(column, key=lambda b: b.bounding_box.y)
            
            # Merge adjacent boxes
            current_group = [column_sorted[0]]
            
            for box in column_sorted[1:]:
                last_box = current_group[-1]
                
                # Check if vertically adjacent AND no line between
                is_adjacent = self._is_vertically_adjacent(
                    last_box.bounding_box, box.bounding_box, max_gap_ratio
                )
                has_line = self._has_horizontal_line_between(
                    last_box.bounding_box, box.bounding_box, horizontal_lines
                )
                
                if is_adjacent and not has_line:
                    current_group.append(box)
                else:
                    merged_boxes.append(self._merge_box_group(current_group, is_vertical=True))
                    current_group = [box]
            
            merged_boxes.append(self._merge_box_group(current_group, is_vertical=True))
        
        return merged_boxes

    def _is_vertically_adjacent(
        self, 
        box1: BoundingBox, 
        box2: BoundingBox, 
        max_gap_ratio: float = 2.0
    ) -> bool:
        """
        Check if box2 is vertically adjacent (below) box1.
        For vertical text merging.
        """
        # box2 should be below box1
        if box2.y < box1.y + box1.height * 0.5:
            return False
        
        # Calculate gap between boxes
        gap = box2.y - (box1.y + box1.height)
        
        # Estimate average character height (for vertical text, width is the "line height")
        avg_width = (box1.width + box2.width) / 2
        estimated_char_height = avg_width * 0.6
        
        # Allow gap up to max_gap_ratio * char_height
        max_gap = max_gap_ratio * estimated_char_height
        
        # Allow some overlap
        return gap < max_gap and gap > -box1.height * 0.3
    
    def _merge_box_group(self, boxes: List[TextBox], is_vertical: bool = False) -> TextBox:
        """
        Merge a group of text boxes into a single box.
        
        Args:
            boxes: List of text boxes to merge
            is_vertical: If True, sort by Y (vertical text), else sort by X
        """
        if len(boxes) == 1:
            return boxes[0]
        
        # Sort boxes based on orientation
        if is_vertical:
            sorted_boxes = sorted(boxes, key=lambda b: b.bounding_box.y)
        else:
            sorted_boxes = sorted(boxes, key=lambda b: b.bounding_box.x)
        
        # Combine text with space
        merged_text = " ".join(box.text for box in sorted_boxes)
        
        # Calculate bounding box that encompasses all boxes
        all_x = []
        all_y = []
        all_points = []
        
        for box in boxes:
            all_x.extend([box.bounding_box.x, box.bounding_box.x + box.bounding_box.width])
            all_y.extend([box.bounding_box.y, box.bounding_box.y + box.bounding_box.height])
            all_points.extend(box.bounding_box.points)
        
        min_x, max_x = min(all_x), max(all_x)
        min_y, max_y = min(all_y), max(all_y)
        
        # Create merged bounding box points (simple rectangle)
        merged_points = [
            [min_x, min_y],
            [max_x, min_y],
            [max_x, max_y],
            [min_x, max_y]
        ]
        
        # Average confidence
        avg_confidence = sum(box.confidence for box in boxes) / len(boxes)
        
        merged_bbox = BoundingBox(
            x=min_x,
            y=min_y,
            width=max_x - min_x,
            height=max_y - min_y,
            points=merged_points,
            rotation_angle=boxes[0].bounding_box.rotation_angle
        )
        
        # Use first box's ID (or generate new one)
        import uuid
        
        return TextBox(
            id=str(uuid.uuid4()),
            text=merged_text,
            confidence=avg_confidence,
            bounding_box=merged_bbox
        )


# Singleton instance
_tiling_service: Optional[TilingService] = None


def get_tiling_service() -> TilingService:
    """Get or create tiling service singleton."""
    global _tiling_service
    if _tiling_service is None:
        _tiling_service = TilingService()
    return _tiling_service


