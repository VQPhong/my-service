"""
ViolationEvaluator - evaluate PPE violations per tracked person within a single frame.

Fixed class sets:
    OK  : head_hat,  hand_glove, face_mask
    NG  : head_bare, hand_bare,  face_bare

Keypoint-based 1:1 exclusive claiming (when kps_map provided):
    Each anatomical region claims exactly 1 nearest PPE bbox; OK always wins over NG:

        HEAD region  (kps 0-4: nose, eyes, ears) → 1 nearest head_hat or head_bare
        FACE region  (kps 0-2: nose, eyes)        → 1 nearest face_mask or face_bare
        LEFT WRIST   (kp  9)                       → 1 nearest hand_glove or hand_bare
        RIGHT WRIST  (kp 10)                       → 1 nearest (from remaining pool)

    "OK wins" = if any OK bbox exists within threshold of the region → claim nearest OK,
    discard all NG for that region.  Unclaimed bboxes are excluded from accepted_ppe_dets.

Keypoint reclassification (when kps_map provided):
    Model hay nhầm lẫn giữa hand_bare và face_bare. Trước khi claiming,
    mỗi detection thuộc hai class này được tự động reclassify dựa trên
    vị trí thực tế so với pose keypoints của person:

        hand_bare / face_bare -> near head only  (kps 0-4) : reclassify -> face_bare
        hand_bare / face_bare -> near wrist only (kps 9-10): reclassify -> hand_bare
        near both / near neither                           : giữ class gốc

Fallback (when kps_map is None):
    Accept all in-bbox PPE detections; OK-wins applied per category.

Return value of evaluate_violations():
    (person_violations, accepted_ppe_dets)
    accepted_ppe_dets = subset of input detections that were claimed, for display/drawing.
"""
import math

_HEAD_OK = "head_hat"
_HEAD_NG = "head_bare"
_HAND_OK = "hand_glove"
_HAND_NG = "hand_bare"
_FACE_OK = "face_mask"
_FACE_NG = "face_bare"

_PPE_CLASSES = {_HEAD_OK, _HEAD_NG, _HAND_OK, _HAND_NG, _FACE_OK, _FACE_NG}

# Asymmetric expansion ratios: more upward to capture head/face above the torso.
_EXPAND_TOP    = 0.30
_EXPAND_BOTTOM = 0.05
_EXPAND_SIDE   = 0.10

# COCO-17 keypoint indices.
_HEAD_KPS = [0, 1, 2, 3, 4]   # nose, left_eye, right_eye, left_ear, right_ear
_FACE_KPS = [0, 1, 2]          # nose, left_eye, right_eye
_HAND_KPS = [9, 10]            # left_wrist, right_wrist

# PPE detection accepted if center is within this fraction of person height from nearest kp.
_KPS_THRESHOLD_RATIO = 0.35

# Map PPE class -> keypoint index list (used in reclassification only).
_CLASS_KPS_MAP: dict[str, list[int]] = {
    _HEAD_OK: _HEAD_KPS,
    _HEAD_NG: _HEAD_KPS,
    _FACE_OK: _FACE_KPS,
    _FACE_NG: _FACE_KPS,
    _HAND_OK: _HAND_KPS,
    _HAND_NG: _HAND_KPS,
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _is_near_keypoints(
    ppe_cx: float,
    ppe_cy: float,
    keypoints,
    kp_indices: list[int],
    threshold: float,
) -> bool:
    """True if (ppe_cx, ppe_cy) is within threshold of any visible keypoint."""
    for i in kp_indices:
        if i >= len(keypoints):
            continue
        kp = keypoints[i]
        if kp is None:
            continue
        kconf = float(kp[2]) if len(kp) > 2 else 1.0
        if kconf < 0.1:
            continue
        if math.hypot(ppe_cx - float(kp[0]), ppe_cy - float(kp[1])) <= threshold:
            return True
    return False


def _kp_pos(keypoints, idx: int):
    """Return (x, y) of keypoint idx if visible, else None."""
    if idx >= len(keypoints):
        return None
    kp = keypoints[idx]
    if kp is None:
        return None
    kconf = float(kp[2]) if len(kp) > 2 else 1.0
    if kconf < 0.1:
        return None
    return (float(kp[0]), float(kp[1]))


def _min_dist_to_region(cx: float, cy: float, keypoints, kp_indices: list[int]) -> float | None:
    """Min distance from (cx, cy) to any visible keypoint in region. None if all invisible."""
    min_d = None
    for i in kp_indices:
        if i >= len(keypoints):
            continue
        kp = keypoints[i]
        if kp is None:
            continue
        kconf = float(kp[2]) if len(kp) > 2 else 1.0
        if kconf < 0.1:
            continue
        d = math.hypot(cx - float(kp[0]), cy - float(kp[1]))
        if min_d is None or d < min_d:
            min_d = d
    return min_d


def _claim_region(
    keypoints,
    kp_indices: list[int],
    kps_threshold: float,
    candidates: list[tuple[int, str, float, float]],  # (pi, reclassified_cls, cx, cy)
    ok_class: str,
    ng_class: str,
) -> int | None:
    """
    Claim 1 PPE detection for a multi-keypoint region (head or face).
    Uses min distance to any visible keypoint in the region.
    OK-wins: if any OK within threshold → claim nearest OK; else nearest NG.
    Returns index into ppe_dets, or None.
    """
    with_dist: list[tuple[int, str, float]] = []
    for pi, cls, cx, cy in candidates:
        if cls not in (ok_class, ng_class):
            continue
        d = _min_dist_to_region(cx, cy, keypoints, kp_indices)
        if d is None:
            continue  # no visible kp in this region → skip
        with_dist.append((pi, cls, d))

    within = [(pi, cls, d) for pi, cls, d in with_dist if d <= kps_threshold]
    if not within:
        return None

    ok_w = [(pi, d) for pi, cls, d in within if cls == ok_class]
    if ok_w:
        return min(ok_w, key=lambda x: x[1])[0]

    ng_w = [(pi, d) for pi, cls, d in within if cls == ng_class]
    if ng_w:
        return min(ng_w, key=lambda x: x[1])[0]

    return None


def _claim_wrist(
    kp_pos,             # (x, y) or None
    kps_threshold: float,
    candidates: list[tuple[int, str, float, float]],  # (pi, reclassified_cls, cx, cy)
    excluded_pi: int | None,
    ok_class: str,
    ng_class: str,
) -> int | None:
    """
    Claim 1 PPE detection for a single wrist keypoint.
    excluded_pi: skip this index (already claimed by the other wrist).
    OK-wins: if any OK within threshold → claim nearest OK; else nearest NG.
    Returns index into ppe_dets, or None.
    """
    if kp_pos is None:
        return None
    kx, ky = kp_pos

    with_dist: list[tuple[int, str, float]] = []
    for pi, cls, cx, cy in candidates:
        if cls not in (ok_class, ng_class):
            continue
        if pi == excluded_pi:
            continue
        d = math.hypot(cx - kx, cy - ky)
        with_dist.append((pi, cls, d))

    within = [(pi, cls, d) for pi, cls, d in with_dist if d <= kps_threshold]
    if not within:
        return None

    ok_w = [(pi, d) for pi, cls, d in within if cls == ok_class]
    if ok_w:
        return min(ok_w, key=lambda x: x[1])[0]

    ng_w = [(pi, d) for pi, cls, d in within if cls == ng_class]
    if ng_w:
        return min(ng_w, key=lambda x: x[1])[0]

    return None


def _expand_bbox(bbox: list) -> tuple:
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    return (
        x1 - w * _EXPAND_SIDE,
        y1 - h * _EXPAND_TOP,
        x2 + w * _EXPAND_SIDE,
        y2 + h * _EXPAND_BOTTOM,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def evaluate_violations(
    tracked_persons: list,
    detections: list,
    kps_map: dict | None = None,
) -> tuple[list, list]:
    """
    For each tracked person, find overlapping PPE detections and assess compliance.

    When keypoints are available, uses exclusive 1:1 claiming per anatomical region
    (OK wins over NG; unclaimed bboxes excluded from accepted_ppe_dets).

    Args:
        tracked_persons : output of PersonTracker.update()
            [{"track_id": int, "bbox": [x1,y1,x2,y2], "confidence": float}, ...]
        detections      : flat detection list from the detector
        kps_map         : optional {track_id: keypoints}

    Returns:
        (person_violations, accepted_ppe_dets)
        person_violations: [
            {
                "track_id", "bbox", "confidence",
                "head": "head_hat"|"head_bare"|None,
                "hands": "hand_glove"|"hand_bare"|None,
                "face": "face_mask"|"face_bare"|None,
                "violations": [...], "is_violation": bool,
            }, ...
        ]
        accepted_ppe_dets: subset of input detections that were claimed for display.
    """
    ppe_dets = [d for d in detections if d.get("class_name") in _PPE_CLASSES]
    accepted_indices: set[int] = set()
    result = []

    for person in tracked_persons:
        bbox     = person["bbox"]
        ex1, ey1, ex2, ey2 = _expand_bbox(bbox)
        person_h = bbox[3] - bbox[1]
        kps_threshold = person_h * _KPS_THRESHOLD_RATIO
        keypoints = (kps_map or {}).get(person["track_id"])

        # -- Step 1: collect candidates inside expanded bbox + reclassify ------
        # candidates: (pi, reclassified_cls, cx, cy)
        candidates: list[tuple[int, str, float, float]] = []
        for pi, d in enumerate(ppe_dets):
            cls = d.get("class_name", "")
            bx1, by1, bx2, by2 = d["bbox"]
            cx = (bx1 + bx2) / 2
            cy = (by1 + by2) / 2

            if not (ex1 <= cx <= ex2 and ey1 <= cy <= ey2):
                continue

            # Reclassify hand_bare ↔ face_bare based on anatomical position
            if cls in (_HAND_NG, _FACE_NG) and keypoints is not None:
                near_head  = _is_near_keypoints(cx, cy, keypoints, _HEAD_KPS,  kps_threshold)
                near_wrist = _is_near_keypoints(cx, cy, keypoints, _HAND_KPS, kps_threshold)
                if near_head and not near_wrist:
                    cls = _FACE_NG
                elif near_wrist and not near_head:
                    cls = _HAND_NG

            candidates.append((pi, cls, cx, cy))

        if not candidates:
            result.append({
                "track_id":    person["track_id"],
                "bbox":        person["bbox"],
                "confidence":  person["confidence"],
                "head":        None,
                "hands":       None,
                "face":        None,
                "violations":  [],
                "is_violation": False,
            })
            continue

        # Build lookup: pi -> reclassified class (for status reading after claiming)
        pi_to_cls = {pi: cls for pi, cls, cx, cy in candidates}

        if keypoints is not None:
            # -- Exclusive region claiming ------------------------------------
            head_idx = _claim_region(keypoints, _HEAD_KPS, kps_threshold, candidates, _HEAD_OK, _HEAD_NG)
            face_idx = _claim_region(keypoints, _FACE_KPS, kps_threshold, candidates, _FACE_OK, _FACE_NG)

            lw_pos = _kp_pos(keypoints, 9)
            rw_pos = _kp_pos(keypoints, 10)
            lw_idx = _claim_wrist(lw_pos, kps_threshold, candidates, None,    _HAND_OK, _HAND_NG)
            rw_idx = _claim_wrist(rw_pos, kps_threshold, candidates, lw_idx, _HAND_OK, _HAND_NG)

            for idx in (head_idx, face_idx, lw_idx, rw_idx):
                if idx is not None:
                    accepted_indices.add(idx)

            # Use reclassified class for status (not original ppe_dets class)
            head_status: str | None = pi_to_cls.get(head_idx) if head_idx is not None else None
            face_status: str | None = pi_to_cls.get(face_idx) if face_idx is not None else None
            hand_statuses: list[str] = [
                pi_to_cls[i] for i in (lw_idx, rw_idx) if i is not None
            ]

        else:
            # -- Fallback: no keypoints; accept all in-bbox, OK-wins ----------
            head_pis: dict[str, list[int]] = {"ok": [], "ng": []}
            face_pis: dict[str, list[int]] = {"ok": [], "ng": []}
            hand_pis: dict[str, list[int]] = {"ok": [], "ng": []}

            for pi, cls, cx, cy in candidates:
                if   cls == _HEAD_OK: head_pis["ok"].append(pi)
                elif cls == _HEAD_NG: head_pis["ng"].append(pi)
                elif cls == _HAND_OK: hand_pis["ok"].append(pi)
                elif cls == _HAND_NG: hand_pis["ng"].append(pi)
                elif cls == _FACE_OK: face_pis["ok"].append(pi)
                elif cls == _FACE_NG: face_pis["ng"].append(pi)

            if head_pis["ok"]:
                head_status = _HEAD_OK
                accepted_indices.update(head_pis["ok"])
            elif head_pis["ng"]:
                head_status = _HEAD_NG
                accepted_indices.update(head_pis["ng"])
            else:
                head_status = None

            if face_pis["ok"]:
                face_status = _FACE_OK
                accepted_indices.update(face_pis["ok"])
            elif face_pis["ng"]:
                face_status = _FACE_NG
                accepted_indices.update(face_pis["ng"])
            else:
                face_status = None

            if hand_pis["ok"]:
                hand_statuses = [_HAND_OK]
                accepted_indices.update(hand_pis["ok"])
            elif hand_pis["ng"]:
                hand_statuses = [_HAND_NG]
                accepted_indices.update(hand_pis["ng"])
            else:
                hand_statuses = []

        # Hand: OK wins over NG
        if _HAND_OK in hand_statuses:
            hand_status: str | None = _HAND_OK
        elif _HAND_NG in hand_statuses:
            hand_status = _HAND_NG
        else:
            hand_status = None

        violations = []
        if head_status == _HEAD_NG:
            violations.append(_HEAD_NG)
        if hand_status == _HAND_NG:
            violations.append(_HAND_NG)
        if face_status == _FACE_NG:
            violations.append(_FACE_NG)

        result.append({
            "track_id":    person["track_id"],
            "bbox":        person["bbox"],
            "confidence":  person["confidence"],
            "head":        head_status,
            "hands":       hand_status,
            "face":        face_status,
            "violations":  violations,
            "is_violation": bool(violations),
        })

    accepted_ppe_dets = [ppe_dets[i] for i in sorted(accepted_indices)]
    return result, accepted_ppe_dets


# ---------------------------------------------------------------------------
# Legacy helper (kept for backward compatibility, no longer called internally)
# ---------------------------------------------------------------------------

# Mapping: NG class -> (OK class, person verdict key, OK verdict value)
_NG_SUPPRESS: dict[str, tuple[str, str, str]] = {
    _HEAD_NG: (_HEAD_OK, "head",  _HEAD_OK),
    _HAND_NG: (_HAND_OK, "hands", _HAND_OK),
    _FACE_NG: (_FACE_OK, "face",  _FACE_OK),
}


def suppress_ng_when_ok(person_violations: list, detections: list) -> list:
    """
    [Legacy] Remove NG class detections from `detections` for each person that already
    has the corresponding OK class detected. Superseded by the claiming logic in
    evaluate_violations(); kept for external callers.
    """
    if not person_violations or not detections:
        return detections

    suppressed: set[int] = set()

    for i, d in enumerate(detections):
        cls = d.get("class_name", "")
        if cls not in _NG_SUPPRESS:
            continue

        ok_cls, verdict_key, ok_val = _NG_SUPPRESS[cls]
        bx1, by1, bx2, by2 = d["bbox"]
        cx = (bx1 + bx2) / 2
        cy = (by1 + by2) / 2

        for pv in person_violations:
            if pv.get(verdict_key) != ok_val:
                continue
            ex1, ey1, ex2, ey2 = _expand_bbox(pv["bbox"])
            if ex1 <= cx <= ex2 and ey1 <= cy <= ey2:
                suppressed.add(i)
                break

    return [d for i, d in enumerate(detections) if i not in suppressed]
