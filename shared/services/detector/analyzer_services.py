from datetime import datetime
from pathlib import Path

from shared.core.rules import NG_CLASSES, OK_CLASSES
from shared.utils.detector.detector_utils import split_detections, expand_bbox
from shared.schemas.camera.analystic_schema import FrameViolationResult

def combine_detections(
    detections_person,
    detections_hatbare,
    detections_gloves,
    detections_masks,
    expand_ratio=0.2,
):
    """
    Expand the bbox of person detected by (1 + expand_ratio).
    All detections fall inside are considered as current person's gears.
    Does not affect input's detections_person bbox in result.
    :param detections_person: result of detect person
    :param detections_hatbare: result of detect helmet/head bare
    :param detections_gloves: result of detect gloves/hand bare
    :param detections_masks: result of detect masked/face bare
    :param expand_ratio: in calculating, expand the bbox of current person to (1 + X) ratio (does not affect real bbox)
    :return: Final combined detections for analyst, deciding if a person is considered ass OK, NG or Warning
    """

    combined = []

    for person in detections_person:
        px1, py1, px2, py2 = expand_bbox(person["bbox"], None, expand_ratio)

        has_head_hat = False
        has_head_bare = False
        has_mask = False
        has_not_mask = False

        hand_bare_count = 0
        hand_glove_count = 0

        # CHECK HEAD
        for head in detections_hatbare:
            hx1, hy1, hx2, hy2 = head["bbox"]
            cx, cy = (hx1 + hx2) / 2, (hy1 + hy2) / 2

            if px1 <= cx <= px2 and py1 <= cy <= py2:
                if head["class_name"] == "head_hat":
                    has_head_hat = True
                elif head["class_name"] == "head_bare":
                    has_head_bare = True

        if has_head_hat:
            has_head_bare = False

        # CHECK HANDS
        for hand in detections_gloves:
            hx1, hy1, hx2, hy2 = hand["bbox"]
            cx, cy = (hx1 + hx2) / 2, (hy1 + hy2) / 2

            if px1 <= cx <= px2 and py1 <= cy <= py2:
                if hand["class_name"] == "hand_bare":
                    hand_bare_count += 1
                elif hand["class_name"] == "hand_gloves":
                    hand_glove_count += 1

        # CHECK MASK
        for mask in detections_masks:
            hx1, hy1, hx2, hy2 = mask["bbox"]
            cx, cy = (hx1 + hx2) / 2, (hy1 + hy2) / 2

            if px1 <= cx <= px2 and py1 <= cy <= py2:
                if mask["class_name"] == "face_mask":
                    has_mask = True

        if not has_mask:
            for head in detections_hatbare:
                hx1, hy1, hx2, hy2 = head["bbox"]
                cx, cy = (hx1 + hx2) / 2, (hy1 + hy2) / 2

                if px1 <= cx <= px2 and py1 <= cy <= py2:
                    if head["class_name"] == "face_bare":
                        has_not_mask = True
                        break

        # COMBINE FINAL CLASS
        if has_head_hat and hand_glove_count >= 2 and has_mask:
            final_class = "ok"
        elif has_head_bare or hand_bare_count >= 1 or has_not_mask:
            final_class = "ng"
        else:
            final_class = "warning"

        combined.append({
            "class": final_class,
            "bbox": person["bbox"],
            "confidence": person.get("confidence", 0.5),
        })

    return combined


def analyze_frame(frame_data: dict) -> FrameViolationResult:
    """
    :param frame_data: metadata of the frame, alongside with frame's objects detections
    :return: analyst result, counting number of person OK, NG and Warning
    """
    frame_id = Path(frame_data["raw"]).name

    timestamp = datetime.strptime(
        frame_data["timestamp"], "%Y%m%d_%H%M%S_%f"
    )

    persons, head, hands, masks = split_detections(frame_data["detections"])

    combined = combine_detections(persons, head, hands, masks)

    ok_count = 0
    ng_count = 0
    warning_count = 0

    for p in combined:
        if p["class"] in OK_CLASSES:
            ok_count += 1
        elif p["class"] in NG_CLASSES:
            ng_count += 1
        else:
            warning_count += 1

    return FrameViolationResult(
        frame_id=frame_id,
        timestamp=timestamp,
        ok_count=ok_count,
        ng_count=ng_count,
        warning_count=warning_count,
    )
