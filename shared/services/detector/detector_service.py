import asyncio
import cv2
import numpy as np

from shared.engine.object_tracking import MultiObjectTracking
from shared.utils.detector.bbox_handling_utils import expand_bbox
from shared.utils.detector.detector_utils import (
    detect_object,
    detect_object_specific_class,
    detect_object_specific_class_batch,
    detect_object_batch,
)
from shared.utils.detector.yolo_models_utils import get_model

RESIZED_SIZE = (640, 640)
EXPAND_RATIO = 0.1 # For expanding bbox while calculating by 1 + X

mot = MultiObjectTracking()
tracker = mot.ocsort()

# -- Letterbox / crop helpers --------------------------------------------------

_PART_TARGET   = 640    # letterbox target size for part models
_EXPAND_TOP    = 0.30   # expand upward from person bbox (toward head/face)
_EXPAND_BOTTOM = 0.05
_EXPAND_SIDE   = 0.10


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _expand_person_bbox(
    bbox: list, frame_w: int, frame_h: int
) -> tuple[int, int, int, int]:
    """Asymmetrically expand person bbox and clamp to frame bounds."""
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    return (
        int(_clamp(x1 - w * _EXPAND_SIDE,   0, frame_w)),
        int(_clamp(y1 - h * _EXPAND_TOP,    0, frame_h)),
        int(_clamp(x2 + w * _EXPAND_SIDE,   0, frame_w)),
        int(_clamp(y2 + h * _EXPAND_BOTTOM, 0, frame_h)),
    )


def _letterbox(
    img: np.ndarray, target: int = _PART_TARGET
) -> tuple[np.ndarray, float, int, int]:
    """
    Resize img to targetxtarget preserving aspect ratio, pad with grey.

    Returns:
        padded : targetxtarget uint8 BGR image
        scale  : resize scale applied to both axes
        pad_w  : left-side horizontal padding (pixels)
        pad_h  : top-side vertical padding (pixels)
    """
    h, w = img.shape[:2]
    scale = min(target / w, target / h)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w = (target - new_w) // 2
    pad_h = (target - new_h) // 2
    padded = cv2.copyMakeBorder(
        resized,
        top=pad_h, bottom=target - new_h - pad_h,
        left=pad_w, right=target - new_w - pad_w,
        borderType=cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    return padded, scale, pad_w, pad_h


def _unletterbox_bbox(
    bbox: list,
    scale: float,
    pad_w: int,
    pad_h: int,
    origin_x: int,
    origin_y: int,
) -> list[float]:
    """
    Map a detection bbox from letterboxed space back to full-res coordinates.

    Args:
        bbox     : [x1, y1, x2, y2] in letterboxed (targetxtarget) space.
        scale    : scale factor from _letterbox().
        pad_w    : left padding in pixels from _letterbox().
        pad_h    : top padding in pixels from _letterbox().
        origin_x : x-offset of the crop inside the full-res frame.
        origin_y : y-offset of the crop inside the full-res frame.

    Returns:
        [x1, y1, x2, y2] in full-res frame coordinates.
    """
    x1, y1, x2, y2 = bbox
    return [
        origin_x + (x1 - pad_w) / scale,
        origin_y + (y1 - pad_h) / scale,
        origin_x + (x2 - pad_w) / scale,
        origin_y + (y2 - pad_h) / scale,
    ]

# -- Pose detection helpers ----------------------------------------------------

_POSE_CONF          = 0.25
_POSE_KP_MIN        = 11  # minimum keypoints required
_LEFT_SHOULDER      = 5
_RIGHT_SHOULDER     = 6
_LEFT_WRIST         = 9
_RIGHT_WRIST        = 10


def _is_hand_raised(kp: np.ndarray) -> bool:
    """True if either wrist keypoint is above (lower y) the corresponding shoulder."""
    if kp is None or kp.shape[0] < _POSE_KP_MIN:
        return False
    ls = kp[_LEFT_SHOULDER]
    rs = kp[_RIGHT_SHOULDER]
    lw = kp[_LEFT_WRIST]
    rw = kp[_RIGHT_WRIST]
    if np.isnan(ls).any() or np.isnan(rs).any() or np.isnan(lw).any() or np.isnan(rw).any():
        return False
    return bool(lw[1] < ls[1] or rw[1] < rs[1])


def _detect_pose_for_crops(crops_data: list) -> list:
    """
    Synchronous: run pose model on a batch of
    (lb_img, scale, pad_w, pad_h, origin_x, origin_y) tuples.

    Returns list[tuple[bool, list|None]]:
        - bool       : True if a raised hand is detected.
        - list|None  : keypoints in full-frame space as [[x, y], ...] (17 pts),
                       None where keypoint is not visible, or None if no person found.
    """
    if not crops_data:
        return []

    pose_model = get_model("pose-model")
    lb_imgs = [item[0] for item in crops_data]

    try:
        pose_results = pose_model.predict(source=lb_imgs, conf=_POSE_CONF, verbose=False)
    except Exception:
        return [(False, None)] * len(crops_data)

    out = []
    for result, (_, scale, pad_w, pad_h, origin_x, origin_y) in zip(pose_results, crops_data):
        raised   = False
        best_kps = None
        try:
            kp_data = result.keypoints
            if kp_data is not None and kp_data.data is not None:
                all_kps = kp_data.data.cpu().numpy()  # (N_persons, 17, 3): x, y, conf
                for person_kps in all_kps:
                    if person_kps.shape[0] < _POSE_KP_MIN:
                        continue
                    xy   = person_kps[:, :2]   # (17, 2) in letterbox space
                    conf = person_kps[:, 2]    # (17,)
                    visible = conf > 0.3

                    # Transform xy to full-frame space
                    xy_frame = xy.copy()
                    xy_frame[:, 0] = origin_x + (xy_frame[:, 0] - pad_w) / scale
                    xy_frame[:, 1] = origin_y + (xy_frame[:, 1] - pad_h) / scale

                    # Mask invisible keypoints as NaN for raise check
                    kp_check = xy_frame.copy().astype(float)
                    kp_check[~visible] = np.nan
                    if _is_hand_raised(kp_check):
                        raised = True

                    # Store first person's keypoints for skeleton drawing
                    if best_kps is None:
                        best_kps = [
                            [float(xy_frame[i, 0]), float(xy_frame[i, 1])]
                            if visible[i] else None
                            for i in range(len(xy_frame))
                        ]

                    if raised:
                        break
        except Exception:
            pass
        out.append((raised, best_kps))

    return out


async def run_pose_detection_for_persons_batch(
    frames: list,
    persons_per_frame: list,
) -> list:
    """
    Run pose detection on person crops to determine hand-raise status and keypoints.

    Args:
        frames: list of BGR np.ndarray (original resolution).
        persons_per_frame: list[list[dict]] - person dicts per frame with "bbox" key.

    Returns:
        list[list[tuple[bool, list|None]]] - per frame: one tuple per person:
            (raised: bool, keypoints: [[x,y],...] in frame space | None)
    """
    results: list = [[(False, None)] * len(persons) for persons in persons_per_frame]

    crops_data: list = []
    indices: list    = []  # (frame_idx, person_idx)

    for fi, (frame, persons) in enumerate(zip(frames, persons_per_frame)):
        fh, fw = frame.shape[:2]
        for pi, person in enumerate(persons):
            try:
                cx1, cy1, cx2, cy2 = _expand_person_bbox(person["bbox"], fw, fh)
                crop_img = frame[cy1:cy2, cx1:cx2]
                if crop_img.size == 0:
                    continue
                lb_img, scale, pad_w, pad_h = _letterbox(crop_img)
                crops_data.append((lb_img, scale, pad_w, pad_h, cx1, cy1))
                indices.append((fi, pi))
            except Exception:
                pass

    if not crops_data:
        return results

    loop = asyncio.get_event_loop()
    pose_list = await loop.run_in_executor(None, _detect_pose_for_crops, crops_data)

    for (fi, pi), pose_result in zip(indices, pose_list):
        results[fi][pi] = pose_result

    return results


async def run_person_detection(resized):
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None, detect_object_specific_class, "yolov8n", resized, 0.2, 0.45, 0
    )


async def run_person_detection_batch(resized_list: list) -> list:
    """Run yolov8n person detection on a batch of pre-resized frames."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None, detect_object_specific_class_batch, "yolov8n", resized_list, 0.2, 0.45, 0
    )


async def run_part_detection(model, crop, conf = 0.3, iou = 0.45):
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None, detect_object, model, crop, conf, iou
    )


async def run_part_detection_batch(
    model_key: str,
    crops: list,
    conf: float = 0.3,
    iou: float = 0.45,
) -> list:
    """
    Batch inference cho PPE part models - toàn bộ crops gộp thành 1 GPU call.

    Args:
        model_key : key trong config.json (vd. "head-hand3", "mask-v2").
        crops     : list of BGR np.ndarray đã letterbox (cùng kích thước).
        conf, iou : detection thresholds.

    Returns:
        list[list[dict]] - one detection list per crop, same order as input.
    """
    if not crops:
        return []
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None, detect_object_batch, model_key, crops, conf, iou
    )


def crop_center(frame, bbox, size=640):
    """
    Returns a square crop (size x size) centered on the detected person.
    bbox = [x1, y1, x2, y2]
    """
    h, w, _ = frame.shape
    x1, y1, x2, y2 = bbox
    cx = int((x1 + x2) / 2)
    cy = int((y1 + y2) / 2)

    half = size // 2
    left   = max(0, cx - half)
    right  = min(w, cx + half)
    top    = max(0, cy - half)
    bottom = min(h, cy + half)

    crop = frame[top:bottom, left:right]

    # If crop too small (edge cases), pad
    crop = cv2.copyMakeBorder(
        crop,
        top=0, bottom=size - crop.shape[0],
        left=0, right=size - crop.shape[1],
        borderType=cv2.BORDER_CONSTANT,
        value=[0, 0, 0]
    )

    return crop, left, top


def crop_center_with_bias(frame, bbox, size=640, bias_x=0.0, bias_y=0.0):
    """
    Returns a square crop (size x size) biased upward (~bias_x% of bbox).
    bbox = [x1, y1, x2, y2]
    """
    h, w, _ = frame.shape
    x1, y1, x2, y2 = bbox

    bbox_w = x2 - x1
    cx = int((x1 + x2) / 2 - bias_x * bbox_w)

    bbox_h = y2 - y1
    cy = int((y1 + y2) / 2 - bias_y * bbox_h)

    half = size // 2

    left   = max(0, cx - half)
    right  = min(w, cx + half)
    top    = max(0, cy - half)
    bottom = min(h, cy + half)

    crop = frame[top:bottom, left:right]

    # ---- Pad if near border ----
    crop = cv2.copyMakeBorder(
        crop,
        top=0, bottom=size - crop.shape[0],
        left=0, right=size - crop.shape[1],
        borderType=cv2.BORDER_CONSTANT,
        value=[0, 0, 0]
    )

    return crop, left, top


def combine_detections(detections_person, detections_hatbare, detections_gloves, detections_masks, expand_ratio = 0.2):
    """
    Match each detected person with head/hand detections to determine PPE violations.
    - Check if person wears hat and gloves orr not
    - Derive final PPE class (ok, no hat, no gloves, no hat + no gloves, e.t.c)
    """
    combined = []

    for person in detections_person:
        px1, py1, px2, py2 = expand_bbox(person["bbox"], RESIZED_SIZE, expand_ratio)
        person_conf = person.get("confidence", 0.5)
        person_bbox = person["bbox"]

        # Flags / counters
        has_head_hat = False
        has_head_bare = False

        has_mask = False
        has_not_mask = False

        hand_bare_count = 0
        hand_glove_count = 0

        final_class = ""

        # -----------------------
        # HEAD (hat / bare)
        # -----------------------
        for head in detections_hatbare:
            hx1, hy1, hx2, hy2 = head["bbox"]
            cx, cy = (hx1 + hx2) / 2, (hy1 + hy2) / 2

            if px1 <= cx <= px2 and py1 <= cy <= py2:
                if head["class_name"] == "head_hat":
                    has_head_hat = True
                elif head["class_name"] == "head_bare":
                    has_head_bare = True

        # Hat has priority
        if has_head_hat:
            has_head_bare = False

        # -----------------------
        # HANDS (gloves / bare)
        # -----------------------
        for hand in detections_gloves:
            hx1, hy1, hx2, hy2 = hand["bbox"]
            cx, cy = (hx1 + hx2) / 2, (hy1 + hy2) / 2

            if px1 <= cx <= px2 and py1 <= cy <= py2:
                if hand["class_name"] == "hand_bare":
                    hand_bare_count += 1
                elif hand["class_name"] == "hand_gloves":
                    hand_glove_count += 1

        # -----------------------
        # MASK (mask / bare)
        # -----------------------
        for mask in detections_masks:
            hx1, hy1, hx2, hy2 = mask["bbox"]
            cx, cy = (hx1 + hx2) / 2, (hy1 + hy2) / 2

            if px1 <= cx <= px2 and py1 <= cy <= py2:
                if mask["class_name"] == "face_mask":
                    has_mask = True

        if not has_mask:
            for mask in detections_hatbare:
                hx1, hy1, hx2, hy2 = mask["bbox"]
                cx, cy = (hx1 + hx2) / 2, (hy1 + hy2) / 2

                if px1 <= cx <= px2 and py1 <= cy <= py2:
                    if mask["class_name"] == "face_bare":
                        has_not_mask = True
                        break
        else:
            has_not_mask = False

        # -----------------------
        # FINAL CLASS LOGIC
        # -----------------------
        if final_class == "":
            if has_head_hat and hand_glove_count >= 1 and has_mask:
                final_class = "ok"
            else:
                final_class = "warning"

        combined.append({
            "class": final_class,
            "bbox": person_bbox,
            "confidence": person_conf,
        })

    return combined


def _iou(box1: list, box2: list) -> float:
    """Tính IoU giữa 2 bbox [x1, y1, x2, y2]."""
    ix1 = max(box1[0], box2[0])
    iy1 = max(box1[1], box2[1])
    ix2 = min(box1[2], box2[2])
    iy2 = min(box1[3], box2[3])

    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


# Class có priority cao hơn sẽ thắng khi bbox chồng chéo trong cùng nhóm.
# Số càng lớn -> càng được ưu tiên giữ lại.
_CLASS_PRIORITY: dict[str, int] = {
    "head_bare":  1,
    "head_hat":   2,
    "hand_bare":  1,
    "hand_glove": 2,
}

# Chỉ các class trong cùng nhóm mới so priority với nhau.
_PRIORITY_GROUPS: list[set] = [
    {"head_hat", "head_bare"},
    {"hand_glove", "hand_bare"},
]


def _get_priority_group(class_name: str) -> set | None:
    for group in _PRIORITY_GROUPS:
        if class_name in group:
            return group
    return None


def _merge_detections(detections: list, iou_threshold: float) -> list:
    """
    Gộp bbox chồng chéo theo 2 luật:

    Luật 1 - Cùng class name:
        IoU >= threshold -> loại bbox có confidence thấp hơn.

    Luật 2 - Khác class nhưng cùng priority group:
        IoU >= threshold -> loại class có priority thấp hơn.
        Nếu priority bằng nhau -> loại confidence thấp hơn.

    Các class khác group không ảnh hưởng lẫn nhau.
    """
    if not detections:
        return []

    n = len(detections)
    suppressed = [False] * n

    # Sắp xếp: priority cao -> conf cao -> duyệt trước (greedy giữ phần tử mạnh nhất)
    order = sorted(
        range(n),
        key=lambda i: (_CLASS_PRIORITY.get(detections[i].get("class_name", ""), 0),
                       detections[i].get("confidence", 0)),
        reverse=True,
    )

    for i_pos, i in enumerate(order):
        if suppressed[i]:
            continue

        name_i  = detections[i].get("class_name", "")
        prio_i  = _CLASS_PRIORITY.get(name_i, 0)
        group_i = _get_priority_group(name_i)

        for j_pos in range(i_pos + 1, len(order)):
            j = order[j_pos]
            if suppressed[j]:
                continue

            if _iou(detections[i]["bbox"], detections[j]["bbox"]) < iou_threshold:
                continue

            name_j  = detections[j].get("class_name", "")
            prio_j  = _CLASS_PRIORITY.get(name_j, 0)
            group_j = _get_priority_group(name_j)

            # Luật 1 - cùng class: i đã có conf cao hơn (do sort) -> loại j
            if name_i == name_j:
                suppressed[j] = True
                continue

            # Luật 2 - cùng priority group
            if group_i is not None and group_i == group_j:
                if prio_i > prio_j:
                    suppressed[j] = True
                elif prio_j > prio_i:
                    suppressed[i] = True
                    break                    # i bị loại, không cần so tiếp
                else:
                    suppressed[j] = True    # priority bằng nhau -> i có conf cao hơn
                continue

            # Khác class, khác group -> không merge


    return [detections[i] for i in range(n) if not suppressed[i]]


def array_combine_detections(
    detections_person,
    detections_hatbare,
    detections_gloves,
    detections_masks,
    expand_ratio=0.2,
    iou_threshold=0.9,
):
    """
    Gộp tất cả kết quả phát hiện từ các model khác nhau,
    sau đó loại bbox chồng chéo theo luật priority:
      - Cùng class -> giữ confidence cao nhất
      - Cùng priority group (head_hat/head_bare, hand_glove/hand_bare)
        -> giữ class có priority cao hơn
    """
    combined = detections_person + detections_hatbare + detections_gloves + detections_masks
    return _merge_detections(combined, iou_threshold)


def convert_to_formatted(*detection_lists):
    """
    Convert detections from Input format to Output format (for combining)
    Input format:
        {"class_id": int, "class_name": str, "confidence": float, "bbox": [x1, y1, x2, y2]}

    Output format:
        {"id": 0, "class": str, "conf": float, "box": [x1, y1, x2, y2]}
    """
    formatted = []

    for det_list in detection_lists:
        for det in det_list:
            formatted.append({
                "id": 0,  # always default as requested
                "class": det.get("class_name", ""),
                "conf": round(float(det.get("confidence", 0)), 3),
                "box": list(map(lambda x: int(x), det.get("bbox", [])))
            })


    return formatted


async def ppe_violation_detection(frame, original_width=1920, original_height=1080):
    """
    Detect persons on the full-res frame (YOLO letterboxes internally - no distortion),
    then for each person letterbox-crop from the full-res frame for the part models.
    All returned bbox coordinates are in original (full-res) frame space.
    """
    try:
        fh, fw = frame.shape[:2]

        # Full-res -> YOLO handles letterbox internally; results already in full-res coords.
        detections_person = await run_person_detection(frame)

        all_hatbare: list = []
        all_gloves:  list = []
        all_masks:   list = []

        for person in detections_person:
            try:
                cx1, cy1, cx2, cy2 = _expand_person_bbox(person["bbox"], fw, fh)
                crop_img = frame[cy1:cy2, cx1:cx2]
                if crop_img.size == 0:
                    continue

                lb_img, scale, pad_w, pad_h = _letterbox(crop_img)

                det_parts = await run_part_detection("head-hand3", lb_img, iou=0.8)
                det_mask  = await run_part_detection("mask-v2",    lb_img, conf=0.05)

                for d in det_parts:
                    cls = d.get("class_name")
                    if cls not in {"head_hat", "head_bare", "hand_glove", "hand_bare"}:
                        continue
                    d["bbox"] = _unletterbox_bbox(d["bbox"], scale, pad_w, pad_h, cx1, cy1)
                    if cls.startswith("head_"):
                        all_hatbare.append(d)
                    elif cls.startswith("hand_"):
                        all_gloves.append(d)

                for d in det_mask:
                    d["bbox"] = _unletterbox_bbox(d["bbox"], scale, pad_w, pad_h, cx1, cy1)
                    all_masks.append(d)

            except Exception as e:
                print(f"[PPE Detection] Error processing person crop: {e}")
                continue

        return array_combine_detections(
            detections_person, all_hatbare, all_gloves, all_masks, EXPAND_RATIO
        )

    except Exception as e:
        print(f"[PPE Detection] Global error in ppe_violation_detection: {e}")
        return []


async def run_ppe_for_persons_batch(
    frames: list,
    persons_per_frame: list,
) -> list:
    """
    Run PPE part-model detection for pre-selected persons across all frames.

    Batch strategy (giảm số GPU call từ N×2 xuống còn 2):
      Pass 1 - Collect all person crops + letterbox metadata.
      Pass 2 - asyncio.gather: 1 batch call head-hand3 + 1 batch call mask-v2.
      Pass 3 - Unletterbox, map results back to each frame, combine detections.

    Args:
        frames            : list of BGR np.ndarray frames (original resolution).
        persons_per_frame : list[list[dict]] - selected person dicts per frame,
                            each dict must have at minimum {"bbox": [x1,y1,x2,y2]}.

    Returns:
        list[list[dict]] - per frame: combined person + PPE detection list.
    """
    # -- Pass 1: collect all crops ---------------------------------------------
    # crop_meta: (lb_img, scale, pad_w, pad_h, cx1, cy1, frame_idx)
    crop_meta: list = []

    for fi, (frame, persons) in enumerate(zip(frames, persons_per_frame)):
        if not persons:
            continue
        fh, fw = frame.shape[:2]
        for person in persons:
            try:
                cx1, cy1, cx2, cy2 = _expand_person_bbox(person["bbox"], fw, fh)
                crop_img = frame[cy1:cy2, cx1:cx2]
                if crop_img.size == 0:
                    continue
                lb_img, scale, pad_w, pad_h = _letterbox(crop_img)
                crop_meta.append((lb_img, scale, pad_w, pad_h, cx1, cy1, fi))
            except Exception as e:
                print(f"[PPE for persons batch] crop error frame={fi}: {e}")

    if not crop_meta:
        return [[] for _ in frames]

    lb_imgs = [m[0] for m in crop_meta]

    # -- Pass 2: 2 batch GPU calls chạy concurrent -----------------------------
    parts_batch, masks_batch = await asyncio.gather(
        run_part_detection_batch("head-hand3", lb_imgs, conf=0.3, iou=0.8),
        run_part_detection_batch("mask-v2",    lb_imgs, conf=0.05),
    )

    # -- Pass 3: unletterbox + map về từng frame -------------------------------
    all_hatbare: list[list] = [[] for _ in frames]
    all_gloves:  list[list] = [[] for _ in frames]
    all_masks:   list[list] = [[] for _ in frames]

    for (_, scale, pad_w, pad_h, cx1, cy1, fi), det_parts, det_mask in zip(
        crop_meta, parts_batch, masks_batch
    ):
        for d in det_parts:
            cls = d.get("class_name")
            if cls not in {"head_hat", "head_bare", "hand_glove", "hand_bare"}:
                continue
            d["bbox"] = _unletterbox_bbox(d["bbox"], scale, pad_w, pad_h, cx1, cy1)
            if cls.startswith("head_"):
                all_hatbare[fi].append(d)
            else:
                all_gloves[fi].append(d)

        for d in det_mask:
            d["bbox"] = _unletterbox_bbox(d["bbox"], scale, pad_w, pad_h, cx1, cy1)
            all_masks[fi].append(d)

    return [
        array_combine_detections(
            persons_per_frame[fi], all_hatbare[fi], all_gloves[fi], all_masks[fi], EXPAND_RATIO
        )
        for fi in range(len(frames))
    ]


async def person_detection(frame, original_width=1920, original_height=1080):
    """
    Detect class PERSON only on the full-res frame.
    YOLO letterboxes internally; results are already in full-res coordinates.
    """
    try:
        return await run_person_detection(frame)
    except Exception as e:
        print(f"[Person Detection] error: {e}")
        return []


async def ppe_violation_detection_batch(
    frames: list,
    original_width: int = 1920,
    original_height: int = 1080,
) -> list:
    """
    Batch PPE detection: a single model.predict() call handles all full-res frames
    for person detection (YOLO letterboxes internally - no distortion), then
    per-person letterbox-crops from each full-res frame feed the part models.
    All returned bbox coordinates are in original (full-res) frame space.

    Args:
        frames: list of BGR np.ndarray frames (original resolution).
        original_width, original_height: kept for API compatibility (unused).

    Returns:
        list[list[dict]] - one flat detection list per frame.
    """
    try:
        # Single batch call: full-res frames, YOLO letterboxes internally.
        person_det_batch = await run_person_detection_batch(frames)

        results: list = []
        for frame, detections_person in zip(frames, person_det_batch):
            fh, fw = frame.shape[:2]
            all_hatbare: list = []
            all_gloves:  list = []
            all_masks:   list = []

            for person in detections_person:
                try:
                    cx1, cy1, cx2, cy2 = _expand_person_bbox(person["bbox"], fw, fh)
                    crop_img = frame[cy1:cy2, cx1:cx2]
                    if crop_img.size == 0:
                        continue

                    lb_img, scale, pad_w, pad_h = _letterbox(crop_img)

                    det_parts = await run_part_detection("head-hand3", lb_img, iou=0.8)
                    det_mask  = await run_part_detection("mask-v2",    lb_img, conf=0.05)

                    for d in det_parts:
                        cls = d.get("class_name")
                        if cls not in {"head_hat", "head_bare", "hand_glove", "hand_bare"}:
                            continue
                        d["bbox"] = _unletterbox_bbox(d["bbox"], scale, pad_w, pad_h, cx1, cy1)
                        if cls.startswith("head_"):
                            all_hatbare.append(d)
                        elif cls.startswith("hand_"):
                            all_gloves.append(d)

                    for d in det_mask:
                        d["bbox"] = _unletterbox_bbox(d["bbox"], scale, pad_w, pad_h, cx1, cy1)
                        all_masks.append(d)

                except Exception as e:
                    print(f"[PPE Detection batch] person crop error: {e}")
                    continue

            results.append(array_combine_detections(
                detections_person, all_hatbare, all_gloves, all_masks, EXPAND_RATIO
            ))

        return results

    except Exception as e:
        print(f"[PPE Detection batch] global error: {e}")
        return [[] for _ in frames]

