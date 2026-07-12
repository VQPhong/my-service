import cv2
import numpy as np

from pathlib import Path
from typing import List

from shared.core.setting import TILE_SIZE, TILE_OVERLAP
from shared.schemas.pcb_extractor.pcb_extractor_models import BoundingBoxV2
from shared.services.pcb_extractor.detect_component_services import compute_iou
from shared.utils.images.images_utils import compute_overlap_tiles
from shared.core.paths import TEST_ROOT, ensure_dirs

ensure_dirs()


def detect_text_regions_cv(
    img: np.ndarray,
    output_path="output.png",
    min_area=300,
    min_density=0.12,
    min_proj_ratio=0.2
) -> List[BoundingBoxV2]:

    if img is None:
        raise ValueError("Input image is invalid")

    all_boxes = []

    for angle in range(0, 180, 30):
        if angle == 0:
            rotated = img
            M_inv = np.eye(3)
        else:
            rotated, M = rotate_image(img, angle)
            M_inv = np.vstack([cv2.invertAffineTransform(M), [0, 0, 1]])

        boxes = _detect_single(
            rotated, min_area, min_density, min_proj_ratio
        )

        for box in boxes:
            if angle == 0:
                all_boxes.append(box)
            else:
                mapped = map_box_back(box, M_inv)
                all_boxes.append(mapped)

    merged_boxes = merge_nearby_boxes(all_boxes)

    tiles = compute_overlap_tiles(
        image_shape=img.shape,
        component_boxes=all_boxes,
        tile_size=TILE_SIZE,
        tile_overlap=TILE_OVERLAP
    )

    print("tiles: ", tiles)

    vis = img.copy()
    for x, y, w, h in tiles:
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 2)

    output_file = TEST_ROOT / Path(output_path).name
    cv2.imwrite(str(output_file), vis)

    return [
        BoundingBoxV2(x=x, y=y, w=w, h=h)
        for x, y, w, h in merged_boxes
    ]


def merge_nearby_boxes(boxes: List[tuple], iou_threshold: float = 0.1) -> List[tuple]:
    """
    Merge boxes that overlap significantly using a union strategy.
    
    Args:
        boxes: List of (x, y, w, h) tuples
        iou_threshold: Threshold to consider boxes as "nearby" to be merged. 
                       Since we want to group nearby items, a low threshold is often useful.
    
    Returns:
        List of merged (x, y, w, h) tuples
    """
    if not boxes:
        return []

    # Convert to [x1, y1, x2, y2] format for easier processing
    # boxes is list of (x, y, w, h)
    # We will work with a list of dicts or lists to track 'merged' status
    
    # Structure: {'bbox': [x1, y1, x2, y2], 'active': True}
    pool = []
    for (x, y, w, h) in boxes:
        pool.append({
            'x1': float(x),
            'y1': float(y),
            'x2': float(x + w),
            'y2': float(y + h),
            'active': True
        })

    changed = True
    while changed:
        changed = False
        new_pool = []
        
        # We try to merge 'active' boxes
        # Simple greedy approach: take first active, try to merge with all others
        
        # To avoid O(N^2) every loop, we can just do one pass per while-loop
        # or do a full pass. Let's do a full pass reduction.
        
        for i in range(len(pool)):
            if not pool[i]['active']:
                continue
                
            base = pool[i]
            
            for j in range(i + 1, len(pool)):
                if not pool[j]['active']:
                    continue
                
                candidate = pool[j]
                
                # Check IOU or distance
                # Use compute_iou from shared service
                # compute_iou expects [x1, y1, x2, y2] (list or tuple) or dict
                
                # Prepare bboxes for compute_iou
                bbox_a = [base['x1'], base['y1'], base['x2'], base['y2']]
                bbox_b = [candidate['x1'], candidate['y1'], candidate['x2'], candidate['y2']]
                
                iou = compute_iou(bbox_a, bbox_b)
                
                if iou > iou_threshold:
                    # Merge B into A
                    base['x1'] = min(base['x1'], candidate['x1'])
                    base['y1'] = min(base['y1'], candidate['y1'])
                    base['x2'] = max(base['x2'], candidate['x2'])
                    base['y2'] = max(base['y2'], candidate['y2'])
                    
                    candidate['active'] = False # Mark as merged
                    changed = True
        
        # Filter out inactive
        pool = [p for p in pool if p['active']]

    # Convert back to (x, y, w, h)
    final_boxes = []
    for p in pool:
        x = int(p['x1'])
        y = int(p['y1'])
        w = int(p['x2'] - p['x1'])
        h = int(p['y2'] - p['y1'])
        final_boxes.append((x, y, w, h))
        
    return final_boxes


def rotate_image(img, angle):
    h, w = img.shape[:2]
    center = (w / 2, h / 2)

    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    cos = abs(M[0, 0])
    sin = abs(M[0, 1])

    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)

    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]

    rotated = cv2.warpAffine(img, M, (new_w, new_h))
    return rotated, M


def map_box_back(box, M_inv):
    x, y, w, h = box

    corners = np.array([
        [x, y, 1],
        [x + w, y, 1],
        [x + w, y + h, 1],
        [x, y + h, 1],
    ]).T

    pts = M_inv @ corners
    pts = pts[:2].T

    x_min = np.min(pts[:, 0])
    y_min = np.min(pts[:, 1])
    x_max = np.max(pts[:, 0])
    y_max = np.max(pts[:, 1])

    return (
        int(x_min),
        int(y_min),
        int(x_max - x_min),
        int(y_max - y_min),
    )


def _detect_single(img, min_area, min_density, min_proj_ratio):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    th = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        31, 15
    )

    kernels = [(9, 3), (15, 5), (25, 7)]
    candidate_boxes = []

    for k in kernels:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, k)
        morph = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel)

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
            morph, connectivity=8
        )

        for i in range(1, num_labels):
            x, y, w, h, area = stats[i]

            if area < min_area or w <= 0 or h <= 0:
                continue

            aspect_ratio = w / h
            if not (0.2 < aspect_ratio < 15):
                continue

            roi = morph[y:y+h, x:x+w]
            density = cv2.countNonZero(roi) / (w * h)
            if density < min_density:
                continue

            proj = np.sum(roi > 0, axis=0)
            proj_ratio = np.count_nonzero(proj) / w
            if proj_ratio < min_proj_ratio:
                continue

            candidate_boxes.append((x, y, w, h))

    return candidate_boxes

