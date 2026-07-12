import cv2
import os

from typing import List
from shared.core.setting import TILE_SIZE, TILE_OVERLAP
from shared.schemas.pcb_extractor.pcb_extractor_models import TileMeta


def generate_overlap_tiles(
    image_path: str,
    components: List[dict],
    tile_dir: str
) -> List[TileMeta]:

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Cannot load image")

    os.makedirs(tile_dir, exist_ok=True)

    component_boxes = normalize_components(components)

    tiles = compute_overlap_tiles(
        image_shape=img.shape,
        component_boxes=component_boxes,
        tile_size=TILE_SIZE,
        tile_overlap=TILE_OVERLAP
    )

    tiles_meta: List[TileMeta] = []

    for t in tiles:
        x, y = t["x"], t["y"]
        w, h = t["w"], t["h"]

        tile_img = img[y:y+h, x:x+w]
        tile_name = f"tile_{t['tile_id']}.png"
        tile_path = os.path.join(tile_dir, tile_name)

        cv2.imwrite(tile_path, tile_img)

        tiles_meta.append(
            TileMeta(
                tile_id=t["tile_id"],
                image=tile_name,
                origin=[x, y],
                size=[w, h],
            )
        )

    return tiles_meta



def normalize_components(components: List[dict]) -> List[tuple]:
    boxes = []
    for c in components:
        b = c["bbox"]
        boxes.append((
            float(b["x1"]),
            float(b["y1"]),
            float(b["x2"]),
            float(b["y2"]),
        ))
    return boxes


def is_overlap(
    bx1, by1, bx2, by2,
    tx1, ty1, tx2, ty2
) -> bool:
    return not (
        bx2 <= tx1 or
        bx1 >= tx2 or
        by2 <= ty1 or
        by1 >= ty2
    )


def compute_overlap_tiles(
    image_shape,
    component_boxes: List[tuple],
    tile_size: int,
    tile_overlap: float
) -> List[dict]:

    h, w = image_shape[:2]
    stride = int(tile_size * (1 - tile_overlap))

    tiles = []
    tile_id = 0

    for y in range(0, h, stride):
        for x in range(0, w, stride):
            x1 = min(x + tile_size, w)
            y1 = min(y + tile_size, h)

            overlapped_boxes = []

            for bx1, by1, bx2, by2 in component_boxes:
                if is_overlap(bx1, by1, bx2, by2, x, y, x1, y1):
                    overlapped_boxes.append((bx1, by1, bx2, by2))

            if not overlapped_boxes:
                continue

            tiles.append({
                "tile_id": tile_id,
                "x": x,
                "y": y,
                "w": x1 - x,
                "h": y1 - y,
                "boxes": overlapped_boxes,
            })
            tile_id += 1

    return tiles


def bbox_intersect(box1, box2) -> bool:
    """
    Check if two bounding boxes intersect
    :param box1: x1, y1, x2, y2 of first bbox
    :param box2: x1, y1, x2, y2 of second bbox
    :return:
    """
    ax1, ay1, ax2, ay2 = box1
    bx1, by1, bx2, by2 = box2

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    return inter_x1 < inter_x2 and inter_y1 < inter_y2
