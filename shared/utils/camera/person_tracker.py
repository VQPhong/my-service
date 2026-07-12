"""
PersonTracker - wraps OCSort to assign stable track_id to persons across frames.

Must be reset at the start of each new session via reset().
Output per update: list of {"track_id": int, "bbox": [x1,y1,x2,y2], "confidence": float}
"""

import numpy as np

# Import OCSort directly to avoid loading all tracker dependencies
# (MultiObjectTracking imports ByteTrack/DeepSort/StrongSORT at module level).
from shared.engine.trackers.ocsort.ocsort import OCSort


def _make_ocsort() -> OCSort:
    """Create an OCSort instance using the same defaults as ocsort.yaml."""
    return OCSort(
        det_thresh=0.0,
        max_age=70,
        min_hits=1,
        iou_threshold=0.22136877277096445,
        delta_t=3,
        asso_func="giou",
        inertia=0.3941737016672115,
        use_byte=False,
    )


class PersonTracker:
    """
    Thin wrapper around OCSort for tracking class 'person' only.

    Usage:
        tracker = PersonTracker()
        # On new session:
        tracker.reset()
        # Each frame:
        tracked = tracker.update(person_detections, frame)
    """

    def __init__(self):
        self._tracker = _make_ocsort()

    def reset(self):
        """Reset tracker state - call at the start of each new session."""
        self._tracker = _make_ocsort()

    def update(self, person_detections: list, frame: np.ndarray) -> list:
        """
        Args:
            person_detections: list of dicts with keys
                - bbox [x1, y1, x2, y2]  (in current frame's coordinate space)
                - confidence float
            frame: current BGR frame (passed through to OCSort, which ignores it)

        Returns:
            list of {
                "track_id" : int,
                "bbox"     : [x1, y1, x2, y2],
                "confidence": float,
            }
        """
        if not person_detections:
            # Still update tracker with empty arrays so Kalman states age out correctly.
            try:
                self._tracker.update(
                    np.empty((0, 4), dtype=float),
                    np.empty(0, dtype=float),
                    np.empty(0, dtype=float),
                    frame,
                )
            except Exception:
                pass
            return []

        bboxes    = np.array([d["bbox"]       for d in person_detections], dtype=float)
        confs     = np.array([d["confidence"] for d in person_detections], dtype=float)
        class_ids = np.zeros(len(person_detections), dtype=float)

        try:
            tracks = self._tracker.update(bboxes, confs, class_ids, frame)
        except Exception as e:
            print(f"[PersonTracker] update error: {e}")
            return []

        if tracks is None:
            return []
        if isinstance(tracks, np.ndarray) and tracks.size == 0:
            return []
        if isinstance(tracks, list) and len(tracks) == 0:
            return []

        result = []
        for row in tracks:
            x1, y1, x2, y2, track_id, _, conf = row[:7]
            result.append({
                "track_id":   int(track_id),
                "bbox":       [int(x1), int(y1), int(x2), int(y2)],
                "confidence": round(float(conf), 3),
            })

        return result
