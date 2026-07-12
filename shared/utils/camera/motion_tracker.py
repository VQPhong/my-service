"""
MotionTracker - phát hiện ID collision trong OC-Sort tracking.

OC-Sort có thể gán cùng track_id cho hai người khác nhau khi:
  - Người A rời khỏi frame, OC-Sort tiếp tục predict bbox của A.
  - Người B vào frame ở vị trí gần prediction của A -> Hungarian matching ghép nhầm.
  - Người B thừa hưởng toàn bộ stats tích lũy của A -> kết quả sai.

MotionTracker ngồi trên OC-Sort như một lớp validator: với mỗi raw track_id,
duy trì lịch sử vị trí ngắn và tính velocity trung bình để dự đoán vị trí tiếp theo.
Nếu vị trí thực tế lệch quá ngưỡng so với dự đoán, track_id được coi là bị chiếm
bởi người khác và một final_id mới được cấp.

Cách dùng:
    motion_tracker = MotionTracker(max_displacement_px=250)
    motion_tracker.reset()                          # đầu mỗi session

    tracked = tracker.update(person_dets, frame)    # OC-Sort output
    tracked = motion_tracker.update(frame_idx, tracked)
    for p in tracked:
        p["track_id"] = p.pop("final_id")          # downstream dùng final_id
"""

import math
from collections import deque


class MotionTracker:
    """
    Motion-consistency validator on top of OC-Sort raw track IDs.

    For each raw tracker track_id, maintains a short position history and
    computes a velocity-based predicted position for each frame. If the
    actual position deviates from the prediction by more than
    max_displacement_px × gap_frames, a new final_id is issued - indicating
    that a different person has been incorrectly matched to this track.

    Args:
        max_displacement_px: max pixel distance (per frame gap) before treating
            as a different person. Tune based on typical camera FOV and speed.
        history_len: number of recent positions to keep for velocity estimation.
    """

    def __init__(self, max_displacement_px: int, history_len: int = 5):
        self._max_disp    = max_displacement_px
        self._history_len = history_len

        # raw_tid -> deque of (frame_idx, cx, cy)
        self._history:    dict[int, deque] = {}
        # raw_tid -> last frame_idx seen
        self._last_frame: dict[int, int]   = {}
        # raw_tid -> current final_id
        self._id_map:     dict[int, int]   = {}
        # global monotonic counter (never decremented)
        self._next_id: int = 0

    def reset(self) -> None:
        """Clear all state. Call at the start of each new session."""
        self._history.clear()
        self._last_frame.clear()
        self._id_map.clear()
        self._next_id = 0

    def update(self, frame_idx: int, tracked_persons: list) -> list:
        """
        Validate motion consistency for each tracked person and assign a stable final_id.

        Args:
            frame_idx: sequential frame index within the session (0, 1, 2, ...).
            tracked_persons: output of PersonTracker.update()

        Returns:
            Same list (new dicts) with 'final_id' added. Caller replaces track_id:
                for p in tracked:
                    p["track_id"] = p.pop("final_id")
        """
        result = []
        for person in tracked_persons:
            raw_tid = person["track_id"]
            bbox    = person["bbox"]
            cx = (bbox[0] + bbox[2]) / 2
            cy = (bbox[1] + bbox[3]) / 2

            final_id = self._resolve(frame_idx, raw_tid, cx, cy)
            p = dict(person)
            p["final_id"] = final_id
            result.append(p)
        return result

    # -- Private ---------------------------------------------------------------

    def _resolve(self, frame_idx: int, raw_tid: int, cx: float, cy: float) -> int:
        if raw_tid not in self._history:
            return self._new_id(frame_idx, raw_tid, cx, cy)

        gap = frame_idx - self._last_frame[raw_tid]

        pred_cx, pred_cy = self._predict(self._history[raw_tid], gap)
        distance         = math.hypot(cx - pred_cx, cy - pred_cy)
        max_allowed      = self._max_disp * max(1, gap)

        if distance > max_allowed:
            # Position jump exceeds motion budget: likely a different person.
            return self._new_id(frame_idx, raw_tid, cx, cy)

        self._history[raw_tid].append((frame_idx, cx, cy))
        self._last_frame[raw_tid] = frame_idx
        return self._id_map[raw_tid]

    def _new_id(self, frame_idx: int, raw_tid: int, cx: float, cy: float) -> int:
        self._next_id += 1
        fid = self._next_id
        self._id_map[raw_tid]     = fid
        self._history[raw_tid]    = deque([(frame_idx, cx, cy)], maxlen=self._history_len)
        self._last_frame[raw_tid] = frame_idx
        return fid

    @staticmethod
    def _predict(history: deque, gap: int) -> tuple[float, float]:
        """
        Predict (cx, cy) 'gap' frames ahead using average velocity from history.
        Falls back to last known position when insufficient history.
        Caps extrapolation at history length to limit drift for long absences.
        """
        h = list(history)
        last_cx, last_cy = h[-1][1], h[-1][2]

        if len(h) < 2:
            return last_cx, last_cy

        vx_list, vy_list = [], []
        for i in range(1, len(h)):
            df = h[i][0] - h[i - 1][0]
            if df > 0:
                vx_list.append((h[i][1] - h[i - 1][1]) / df)
                vy_list.append((h[i][2] - h[i - 1][2]) / df)

        if not vx_list:
            return last_cx, last_cy

        avg_vx = sum(vx_list) / len(vx_list)
        avg_vy = sum(vy_list) / len(vy_list)

        eff_gap = min(gap, len(h))
        return last_cx + avg_vx * eff_gap, last_cy + avg_vy * eff_gap
