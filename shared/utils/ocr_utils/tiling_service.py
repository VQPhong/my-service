"""
Tiling Service

Provides tile-based image processing for large images.
Supports cutting tiles with overlap, coordinate normalization, and deduplication.
"""

import logging
import re
import uuid
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import List, Optional, Tuple

import cv2
import numpy as np

from shared.schemas.drawing_translation import BoundingBox, TextBox

logger = logging.getLogger(__name__)

# Regex pattern for numeric-only or technical expressions (numbers, operators, units)
NUMERIC_PATTERN = re.compile(
    r'^[\d\s\.\,\+\-\*\/\=\(\)\%\°\±×÷≤≥<>]+$'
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
TILE_LARGE = TileConfig(size=1280, overlap=160)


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
        self.iou_threshold = iou_threshold
        self.text_similarity_threshold = text_similarity_threshold

    def cut_tiles(self, image: np.ndarray, config: TileConfig) -> List[Tile]:
        """Cut image into overlapping tiles."""
        h, w = image.shape[:2]
        tiles = []
        tile_idx = 0

        stride = config.stride
        tile_size = config.size

        y = 0
        while y < h:
            x = 0
            while x < w:
                x_end = min(x + tile_size, w)
                y_end = min(y + tile_size, h)

                tile_img = image[y:y_end, x:x_end]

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

                x += stride
                if x >= w and x < w + stride - 1:
                    break

            y += stride
            if y >= h and y < h + stride - 1:
                break

        logger.info(f"Cut {len(tiles)} tiles @ {config.size}x{config.size} with overlap {config.overlap}")
        return tiles

    def find_skewed_boxes(self, text_boxes: List[TextBox]) -> List[TextBox]:
        """Find text boxes with skewed rotation (neither horizontal nor vertical)."""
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
        """Create a tile around a specific text box region for re-detection."""
        h, w = image.shape[:2]
        bbox = box.bounding_box

        box_w = bbox.width
        box_h = bbox.height

        pad_w = int(box_w * (padding_ratio - 1) / 2)
        pad_h = int(box_h * (padding_ratio - 1) / 2)

        x_start = max(0, int(bbox.x) - pad_w)
        y_start = max(0, int(bbox.y) - pad_h)
        x_end = min(w, int(bbox.x + box_w) + pad_w)
        y_end = min(h, int(bbox.y + box_h) + pad_h)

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

        tile_img = image[y_start:y_end, x_start:x_end]

        return Tile(
            image=tile_img,
            x_offset=x_start,
            y_offset=y_start,
            tile_width=x_end - x_start,
            tile_height=y_end - y_start,
            index=-1
        )

    def normalize_coordinates(self, text_boxes: List[TextBox], tile: Tile) -> List[TextBox]:
        """Transform text box coordinates from tile-local to global (original image)."""
        normalized = []

        for box in text_boxes:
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
        """Calculate Intersection over Union between two bounding boxes."""
        x1_min, y1_min = box1.x, box1.y
        x1_max, y1_max = box1.x + box1.width, box1.y + box1.height

        x2_min, y2_min = box2.x, box2.y
        x2_max, y2_max = box2.x + box2.width, box2.y + box2.height

        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)

        if inter_x_max <= inter_x_min or inter_y_max <= inter_y_min:
            return 0.0

        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)

        area1 = box1.width * box1.height
        area2 = box2.width * box2.height
        union_area = area1 + area2 - inter_area

        if union_area <= 0:
            return 0.0

        return inter_area / union_area

    def _text_similarity(self, text1: str, text2: str) -> float:
        """Calculate text similarity using SequenceMatcher."""
        return SequenceMatcher(None, text1, text2).ratio()

    def _is_contained(self, inner: BoundingBox, outer: BoundingBox, threshold: float = 0.85) -> bool:
        """Check if inner box is mostly contained within outer box."""
        inner_x_min, inner_y_min = inner.x, inner.y
        inner_x_max, inner_y_max = inner.x + inner.width, inner.y + inner.height

        outer_x_min, outer_y_min = outer.x, outer.y
        outer_x_max, outer_y_max = outer.x + outer.width, outer.y + outer.height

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

        coverage = inter_area / inner_area
        return coverage >= threshold

    def remove_contained_boxes(
        self,
        text_boxes: List[TextBox],
        containment_threshold: float = 0.85
    ) -> List[TextBox]:
        """Remove boxes that are mostly contained within larger boxes."""
        if not text_boxes or len(text_boxes) <= 1:
            return text_boxes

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

            for j in range(i + 1, len(sorted_boxes)):
                if j in removed_indices:
                    continue

                smaller = sorted_boxes[j]

                if self._is_contained(smaller.bounding_box, box.bounding_box, containment_threshold):
                    removed_indices.add(j)

            kept.append(box)

        logger.info(f"Remove contained: {len(text_boxes)} -> {len(kept)} boxes")
        return kept

    def filter_numeric_only(self, text_boxes: List[TextBox]) -> List[TextBox]:
        """Remove boxes that contain only numbers or technical expressions."""
        if not text_boxes:
            return []

        kept = []
        removed_count = 0

        for box in text_boxes:
            text = box.text.strip()

            if not text:
                removed_count += 1
                continue

            if NUMERIC_PATTERN.match(text):
                removed_count += 1
                continue

            kept.append(box)

        if removed_count > 0:
            logger.info(f"Filter numeric: {len(text_boxes)} -> {len(kept)} boxes (removed {removed_count})")

        return kept

    def _has_x_overlap(self, box1: BoundingBox, box2: BoundingBox, min_overlap_ratio: float = 0.3) -> bool:
        """Check if two boxes have X (horizontal) overlap."""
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

    def _has_y_overlap(self, box1: BoundingBox, box2: BoundingBox, min_overlap_ratio: float = 0.5) -> bool:
        """Check if two boxes have Y (vertical) overlap (same line)."""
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

    def _has_similar_rotation(self, box1: BoundingBox, box2: BoundingBox, max_angle_diff: float = 10.0) -> bool:
        """Check if two boxes have similar rotation angle."""
        angle1 = box1.rotation_angle or 0.0
        angle2 = box2.rotation_angle or 0.0

        diff = abs(angle1 - angle2)
        if diff > 180:
            diff = 360 - diff

        return diff <= max_angle_diff

    def _is_vertical_text(self, box: BoundingBox, threshold: float = 30.0) -> bool:
        """Check if text is vertical based on rotation angle AND aspect ratio."""
        angle = box.rotation_angle or 0.0
        normalized_angle = abs(angle)

        while normalized_angle > 180:
            normalized_angle -= 180

        if abs(normalized_angle - 90) <= threshold:
            return True

        if box.width > 0 and box.height > 0:
            aspect_ratio = box.height / box.width
            if aspect_ratio > 2.0:
                return True

        return False

    def _is_horizontal_text(self, box: BoundingBox, threshold: float = 15.0) -> bool:
        """Check if text is horizontal based on rotation angle AND aspect ratio."""
        angle = box.rotation_angle or 0.0
        normalized_angle = abs(angle)

        while normalized_angle > 180:
            normalized_angle -= 180

        if self._is_vertical_text(box, threshold=30.0):
            return False

        if normalized_angle <= threshold or abs(normalized_angle - 180) <= threshold:
            return True

        if box.width > 0 and box.height > 0:
            aspect_ratio = box.width / box.height
            if aspect_ratio >= 1.0:
                return True

        return False

    def _is_skewed_text(self, box: BoundingBox) -> bool:
        """Check if text is skewed (neither horizontal nor vertical)."""
        return not self._is_horizontal_text(box) and not self._is_vertical_text(box)

    def _is_same_column(self, box1: BoundingBox, box2: BoundingBox, x_tolerance_ratio: float = 0.5) -> bool:
        """Check if two boxes are in the same column (for vertical text)."""
        if not self._has_similar_rotation(box1, box2, max_angle_diff=10.0):
            return False

        if not self._is_vertical_text(box1) or not self._is_vertical_text(box2):
            return False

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

        return (overlap_width / min_width) >= x_tolerance_ratio

    def _has_horizontal_overlap(self, box1: BoundingBox, box2: BoundingBox, min_overlap_ratio: float = 0.3) -> bool:
        """Check if two HORIZONTAL boxes have overlap (on the same line and X overlapping)."""
        if not self._is_horizontal_text(box1) or not self._is_horizontal_text(box2):
            return False

        if not self._has_similar_rotation(box1, box2, max_angle_diff=10.0):
            return False

        return self._has_y_overlap(box1, box2, 0.5) and self._has_x_overlap(box1, box2, min_overlap_ratio)

    def _has_vertical_overlap(self, box1: BoundingBox, box2: BoundingBox, min_overlap_ratio: float = 0.3) -> bool:
        """Check if two vertical text boxes have Y overlap (adjacent in column)."""
        if not self._is_vertical_text(box1) or not self._is_vertical_text(box2):
            return False

        if not self._has_similar_rotation(box1, box2, max_angle_diff=10.0):
            return False

        if not self._is_same_column(box1, box2, x_tolerance_ratio=0.3):
            return False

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
        """Merge text boxes that overlap based on their orientation."""
        if not text_boxes or len(text_boxes) <= 1:
            return text_boxes

        horizontal_boxes = [b for b in text_boxes if not self._is_vertical_text(b.bounding_box)]
        vertical_boxes = [b for b in text_boxes if self._is_vertical_text(b.bounding_box)]

        merged_horizontal = self._merge_overlapping_horizontal(horizontal_boxes)
        merged_vertical = self._merge_overlapping_vertical(vertical_boxes)

        merged = merged_horizontal + merged_vertical

        if len(merged) < len(text_boxes):
            logger.info(f"Merge overlapping: {len(text_boxes)} -> {len(merged)} boxes")

        return merged

    def _merge_overlapping_horizontal(self, text_boxes: List[TextBox]) -> List[TextBox]:
        """Merge horizontal text boxes based on X overlap."""
        if not text_boxes or len(text_boxes) <= 1:
            return text_boxes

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
        """Merge a group of overlapping text boxes."""
        if len(boxes) == 1:
            return boxes[0]

        if is_vertical:
            sorted_boxes = sorted(boxes, key=lambda b: b.bounding_box.y)
        else:
            sorted_boxes = sorted(boxes, key=lambda b: b.bounding_box.x)

        merged_text = sorted_boxes[0].text

        for box in sorted_boxes[1:]:
            new_text = box.text

            best_overlap = 0
            for overlap_len in range(1, min(len(merged_text), len(new_text)) + 1):
                if merged_text[-overlap_len:] == new_text[:overlap_len]:
                    best_overlap = overlap_len

            if best_overlap > 0:
                merged_text += new_text[best_overlap:]
            else:
                merged_text += " " + new_text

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
        """Remove duplicate text boxes based on IoU, text similarity, and confidence."""
        if not text_boxes:
            return []

        sorted_boxes = sorted(text_boxes, key=lambda x: x.confidence, reverse=True)

        kept = []
        removed_indices = set()

        for i, box in enumerate(sorted_boxes):
            if i in removed_indices:
                continue

            for j in range(i + 1, len(sorted_boxes)):
                if j in removed_indices:
                    continue

                other = sorted_boxes[j]

                iou = self._calculate_iou(box.bounding_box, other.bounding_box)

                if iou > self.iou_threshold:
                    similarity = self._text_similarity(box.text, other.text)

                    if similarity > self.text_similarity_threshold:
                        removed_indices.add(j)

            kept.append(box)

        logger.info(f"Deduplication: {len(text_boxes)} -> {len(kept)} boxes")
        return kept

    def _is_same_line(self, box1: BoundingBox, box2: BoundingBox, y_tolerance_ratio: float = 0.5) -> bool:
        """Check if two boxes are on the same line based on Y overlap."""
        if not self._has_similar_rotation(box1, box2, max_angle_diff=10.0):
            return False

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

        return (overlap_height / min_height) >= y_tolerance_ratio

    def _is_horizontally_adjacent(self, box1: BoundingBox, box2: BoundingBox, max_gap_ratio: float = 2.0) -> bool:
        """Check if box2 is horizontally adjacent (to the right of) box1."""
        if box2.x < box1.x + box1.width * 0.5:
            return False

        gap = box2.x - (box1.x + box1.width)

        avg_height = (box1.height + box2.height) / 2
        estimated_char_width = avg_height * 0.6

        max_gap = max_gap_ratio * estimated_char_width

        return gap < max_gap and gap > -box1.width * 0.3

    def _is_vertically_adjacent(self, box1: BoundingBox, box2: BoundingBox, max_gap_ratio: float = 2.0) -> bool:
        """Check if box2 is vertically adjacent (below) box1."""
        if box2.y < box1.y + box1.height * 0.5:
            return False

        gap = box2.y - (box1.y + box1.height)

        avg_width = (box1.width + box2.width) / 2
        estimated_char_height = avg_width * 0.6

        max_gap = max_gap_ratio * estimated_char_height

        return gap < max_gap and gap > -box1.height * 0.3

    def detect_lines(
        self,
        image: np.ndarray,
        min_length: int = 50,
        threshold: int = 80
    ) -> Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int, int, int]]]:
        """Detect horizontal and vertical lines in image using Hough transform."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        edges = cv2.Canny(gray, 50, 150, apertureSize=3)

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

                angle = abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)

                if angle < 10 or angle > 170:
                    horizontal_lines.append((x1, y1, x2, y2))
                elif 80 < angle < 100:
                    vertical_lines.append((x1, y1, x2, y2))

        logger.debug(f"Detected {len(horizontal_lines)} horizontal, {len(vertical_lines)} vertical lines")
        return horizontal_lines, vertical_lines

    def assign_cell_ids(
        self,
        image: np.ndarray,
        text_boxes: List[TextBox],
        min_line_length: int = 50
    ) -> List[TextBox]:
        """Assign cell IDs to text boxes based on line detection."""
        if not text_boxes:
            return text_boxes

        h_lines, v_lines = self.detect_lines(image, min_length=min_line_length)

        if not h_lines and not v_lines:
            logger.debug("No table lines detected")
            return text_boxes

        h_positions = sorted(set((l[1] + l[3]) // 2 for l in h_lines))
        v_positions = sorted(set((l[0] + l[2]) // 2 for l in v_lines))

        logger.info(f"Table grid: {len(h_positions)} rows, {len(v_positions)} columns")

        for box in text_boxes:
            center_x = box.bounding_box.x + box.bounding_box.width / 2
            center_y = box.bounding_box.y + box.bounding_box.height / 2

            row = 0
            for y_pos in h_positions:
                if center_y > y_pos:
                    row += 1

            col = 0
            for x_pos in v_positions:
                if center_x > x_pos:
                    col += 1

            box.cell_id = f"{row}_{col}"

        cell_counts = {}
        for box in text_boxes:
            cell_counts[box.cell_id] = cell_counts.get(box.cell_id, 0) + 1

        logger.info(f"Assigned {len(text_boxes)} boxes to {len(cell_counts)} cells")

        return text_boxes

    def _has_vertical_line_between(
        self,
        box1: BoundingBox,
        box2: BoundingBox,
        vertical_lines: List[Tuple[int, int, int, int]],
        tolerance: int = 10
    ) -> bool:
        """Check if there's a vertical line between two horizontally adjacent boxes."""
        if not vertical_lines:
            return False

        gap_left = box1.x + box1.width
        gap_right = box2.x

        y_top = max(box1.y, box2.y)
        y_bottom = min(box1.y + box1.height, box2.y + box2.height)

        if y_bottom <= y_top:
            return False

        for x1, y1, x2, y2 in vertical_lines:
            line_x = (x1 + x2) / 2
            line_y_top = min(y1, y2)
            line_y_bottom = max(y1, y2)

            if gap_left - tolerance <= line_x <= gap_right + tolerance:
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
        """Check if there's a horizontal line between two vertically adjacent boxes."""
        if not horizontal_lines:
            return False

        gap_top = box1.y + box1.height
        gap_bottom = box2.y

        x_left = max(box1.x, box2.x)
        x_right = min(box1.x + box1.width, box2.x + box2.width)

        if x_right <= x_left:
            return False

        for x1, y1, x2, y2 in horizontal_lines:
            line_y = (y1 + y2) / 2
            line_x_left = min(x1, x2)
            line_x_right = max(x1, x2)

            if gap_top - tolerance <= line_y <= gap_bottom + tolerance:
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
        """Merge text boxes on same line, but respect table lines."""
        if not text_boxes:
            return []

        if len(text_boxes) == 1:
            return text_boxes

        h_lines, v_lines = self.detect_lines(image, min_length=min_line_length)

        logger.info(f"Table line detection: {len(h_lines)} horizontal, {len(v_lines)} vertical lines")

        horizontal_boxes = [b for b in text_boxes if self._is_horizontal_text(b.bounding_box)]
        vertical_boxes = [b for b in text_boxes if self._is_vertical_text(b.bounding_box)]
        skewed_boxes = [b for b in text_boxes if self._is_skewed_text(b.bounding_box)]

        merged_horizontal = self._merge_lines_horizontal_with_lines(
            horizontal_boxes, y_tolerance_ratio, max_gap_ratio, v_lines
        )

        merged_vertical = self._merge_lines_vertical_with_lines(
            vertical_boxes, max_gap_ratio, h_lines
        )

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

        sorted_boxes = sorted(text_boxes, key=lambda b: (b.bounding_box.y, b.bounding_box.x))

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

        merged_boxes: List[TextBox] = []

        for line in lines:
            if len(line) == 1:
                merged_boxes.append(line[0])
                continue

            line_sorted = sorted(line, key=lambda b: b.bounding_box.x)

            current_group = [line_sorted[0]]

            for box in line_sorted[1:]:
                last_box = current_group[-1]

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

        sorted_boxes = sorted(text_boxes, key=lambda b: (b.bounding_box.x, b.bounding_box.y))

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

        merged_boxes: List[TextBox] = []

        for column in columns:
            if len(column) == 1:
                merged_boxes.append(column[0])
                continue

            column_sorted = sorted(column, key=lambda b: b.bounding_box.y)

            current_group = [column_sorted[0]]

            for box in column_sorted[1:]:
                last_box = current_group[-1]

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

    def _merge_box_group(self, boxes: List[TextBox], is_vertical: bool = False) -> TextBox:
        """Merge a group of text boxes into a single box."""
        if len(boxes) == 1:
            return boxes[0]

        if is_vertical:
            sorted_boxes = sorted(boxes, key=lambda b: b.bounding_box.y)
        else:
            sorted_boxes = sorted(boxes, key=lambda b: b.bounding_box.x)

        merged_text = " ".join(box.text for box in sorted_boxes)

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

        avg_confidence = sum(box.confidence for box in boxes) / len(boxes)

        merged_bbox = BoundingBox(
            x=min_x,
            y=min_y,
            width=max_x - min_x,
            height=max_y - min_y,
            points=merged_points,
            rotation_angle=boxes[0].bounding_box.rotation_angle
        )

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
