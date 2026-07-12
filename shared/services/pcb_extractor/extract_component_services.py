import os
import json
import cv2

from shared.schemas.pcb_extractor.pcb_extractor_models import (
    ComponentExtractionResult,
    ComponentCandidate,
    BoundingBox,
    Point
)

def preprocess_drawing(
    image_path: str,
    output_path: str
):
    """
    Preprocess black-white technical drawing image
    to enhance components while preserving wires.

    Args:
        image_path: path to input image
        output_path: path to save processed image
        debug: save intermediate images if True
    """

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")

    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)

    bin_img = cv2.adaptiveThreshold(
        img,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=31,
        C=5
    )

    kernel_noise = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    clean = cv2.morphologyEx(
        bin_img,
        cv2.MORPH_OPEN,
        kernel_noise,
        iterations=1
    )

    kernel_thicken = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    thick = cv2.dilate(clean, kernel_thicken, iterations=1)

    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(
        thick,
        cv2.MORPH_CLOSE,
        kernel_close,
        iterations=1
    )

    final = cv2.bitwise_not(closed)

    cv2.imwrite(output_path, final)


def extract_component_candidates(
    binary_image_path: str,
    output_image_path: str,
    output_json_path: str,
    min_area: int = 300,
    min_width: int = 10,
    min_height: int = 10,
    max_aspect_ratio: float = 10.0,
    min_extent: float = 0.15
):
    """
    Extract connected components as candidate component bounding boxes.

    Assumption:
    - Input image is binary
    - Foreground (components + wires) = white (255)
    - Background = black (0)
    """

    os.makedirs(os.path.dirname(output_image_path), exist_ok=True)
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)

    bin_img = cv2.imread(binary_image_path, cv2.IMREAD_GRAYSCALE)
    if bin_img is None:
        raise ValueError(f"Cannot read image: {binary_image_path}")

    _, bin_img = cv2.threshold(bin_img, 127, 255, cv2.THRESH_BINARY)

    h, w = bin_img.shape

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        bin_img,
        connectivity=8
    )

    vis = cv2.cvtColor(bin_img, cv2.COLOR_GRAY2BGR)

    components = []
    comp_id = 0

    for label in range(1, num_labels):  # skip background (0)
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        bw = int(stats[label, cv2.CC_STAT_WIDTH])
        bh = int(stats[label, cv2.CC_STAT_HEIGHT])
        area = int(stats[label, cv2.CC_STAT_AREA])

        if area < min_area:
            continue
        if bw < min_width or bh < min_height:
            continue

        aspect_ratio = max(bw / bh, bh / bw)
        if aspect_ratio > max_aspect_ratio:
            continue

        bbox_area = bw * bh
        extent = area / bbox_area if bbox_area > 0 else 0
        if extent < min_extent:
            continue

        comp_id += 1

        components.append({
            "id": comp_id,
            "bbox": [x, y, x + bw, y + bh],
            "area": area,
            "centroid": {
                "x": float(centroids[label][0]),
                "y": float(centroids[label][1])
            }
        })

        cv2.rectangle(
            vis,
            (x, y),
            (x + bw, y + bh),
            (0, 255, 0),
            2
        )
        cv2.putText(
            vis,
            str(comp_id),
            (x, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 255),
            1
        )

    cv2.imwrite(output_image_path, vis)

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(components, f, indent=2)


def process_drawing_and_extract_components(
    image_path: str,
    work_dir: str
) -> ComponentExtractionResult:
    """
    Full pipeline:
    image -> preprocess -> connected components -> structured output

    Args:
        image_path: path to input image (uploaded via API)
        work_dir: working directory for temporary outputs

    Returns:
        ComponentExtractionResult (Pydantic model)
    """

    os.makedirs(work_dir, exist_ok=True)

    preprocessed_path = os.path.join(work_dir, "preprocessed.jpg")
    vis_path = os.path.join(work_dir, "components_vis.jpg")
    json_path = os.path.join(work_dir, "components_raw.json")

    preprocess_drawing(
        image_path=image_path,
        output_path=preprocessed_path
    )

    extract_component_candidates(
        binary_image_path=preprocessed_path,
        output_image_path=vis_path,
        output_json_path=json_path
    )

    with open(json_path, "r", encoding="utf-8") as f:
        raw_components = json.load(f)

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Cannot reload input image")

    h, w = img.shape

    components = []
    for comp in raw_components:
        components.append(
            ComponentCandidate(
                id=comp["id"],
                bbox=BoundingBox(
                    x1=comp["bbox"][0],
                    y1=comp["bbox"][1],
                    x2=comp["bbox"][2],
                    y2=comp["bbox"][3],
                ),
                area=comp["area"],
                centroid=Point(
                    x=comp["centroid"]["x"],
                    y=comp["centroid"]["y"]
                )
            )
        )

    return ComponentExtractionResult(
        image_width=w,
        image_height=h,
        num_components=len(components),
        components=components
    )
