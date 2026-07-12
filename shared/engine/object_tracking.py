from shared.engine.trackers.strongsort.utils.parser import get_config
from shared.engine.trackers.strongsort.strong_sort import StrongSORT
from shared.engine.trackers.ocsort.ocsort import OCSort
from shared.engine.trackers.bytetrack.byte_tracker import BYTETracker
from pathlib import Path
import numpy as np
# deep_sort_realtime is imported lazily inside deepsort() to avoid loading
# its heavy dependencies (scipy, Pillow, etc.) when only OC-SORT is used.


class MultiObjectTracking:
    def __init__(self):
        self.cfg = get_config()

    def ocsort(self, min_hits=None, max_age=None, iou_threshold=None):
        tracker_config = Path(__file__).parent / "trackers" / "ocsort" / "configs" / "ocsort.yaml"
        self.cfg.merge_from_file(tracker_config)

        min_hits = min_hits if min_hits is not None else self.cfg.ocsort.min_hits
        max_age = max_age if max_age is not None else self.cfg.ocsort.max_age
        iou_threshold = iou_threshold if iou_threshold is not None else self.cfg.ocsort.iou_thresh

        ocsort = OCSort(
            det_thresh=self.cfg.ocsort.det_thresh,
            max_age=max_age,
            min_hits=min_hits,
            iou_threshold=iou_threshold,
            delta_t=self.cfg.ocsort.delta_t,
            asso_func=self.cfg.ocsort.asso_func,
            inertia=self.cfg.ocsort.inertia,
            use_byte=self.cfg.ocsort.use_byte,
        )
        return ocsort

    def bytetrack(self):
        tracker_config = Path(__file__).parent / "trackers" / "bytetrack" / "configs" / "bytetrack.yaml"
        self.cfg.merge_from_file(tracker_config)

        bytetracker = BYTETracker(
            track_thresh=self.cfg.bytetrack.track_thresh,
            match_thresh=self.cfg.bytetrack.match_thresh,
            track_buffer=self.cfg.bytetrack.track_buffer,
            frame_rate=self.cfg.bytetrack.frame_rate
        )
        return bytetracker

    def strongsort(self, n_init=None, max_age=None, max_iou_dist=None, max_dist=None, device="cpu", half=False):
        reid_weights = Path(__file__).parent / "trackers" / "strongsort" / "deep" / "checkpoint" / "osnet_x0_25_msmt17.pt"

        tracker_config = Path(__file__).parent / "trackers" / "strongsort" / "configs" / "strongsort.yaml"
        self.cfg.merge_from_file(tracker_config)

        n_init = n_init if n_init is not None else self.cfg.strongsort.n_init
        max_age = max_age if max_age is not None else self.cfg.strongsort.max_age
        max_iou_dist = max_iou_dist if max_iou_dist is not None else self.cfg.strongsort.max_iou_dist
        max_dist = max_dist if max_dist is not None else self.cfg.strongsort.max_dist

        strongsort = StrongSORT(
            reid_weights,
            device,
            half,
            max_dist=max_dist,
            max_iou_dist=max_iou_dist,
            max_age=max_age,
            max_unmatched_preds=self.cfg.strongsort.max_unmatched_preds,
            n_init=n_init,
            nn_budget=self.cfg.strongsort.nn_budget,
            mc_lambda=self.cfg.strongsort.mc_lambda,
            ema_alpha=self.cfg.strongsort.ema_alpha,
        )
        return strongsort

    def deepsort(self, max_age=80, n_init=1, nn_budget=100, max_cosine_distance=0.1, embedder="mobilenet", half=False, device="cpu"):
        """
        Initialize and return a DeepSORT tracker instance.

        Parameters:
        - max_age: Maximum number of frames to keep a track alive without updates.
        - n_init: Minimum detections before a track is confirmed.
        - nn_budget: Max number of embeddings in the gallery (helps memory efficiency).
        - max_cosine_distance: Threshold for appearance-based matching.
        - embedder: Feature extractor used for re-identification ("mobilenet" is fast & light).
        - half: Whether to use FP16 precision if GPU supported.
        - device: Device to run embedding model ("cpu" or "cuda").

        Returns:
        - DeepSort instance ready to track detections.
        """
        from deep_sort_realtime.deepsort_tracker import DeepSort  # lazy import

        deepsort_tracker = DeepSort(
            max_age=max_age,
            n_init=n_init,
            nn_budget=nn_budget,
            max_cosine_distance=max_cosine_distance,
            embedder=embedder,
            half=half,
            bgr=True,
            embedder_gpu=(device == "cuda"),
        )
        return DeepSortAdapter(deepsort_tracker)


class DeepSortAdapter:
    """
    Adapter to make deep_sort_realtime.DeepSort compatible with StrongSORT/OCSORT interface.
    """
    def __init__(self, tracker):
        self.tracker = tracker

    def update(self, bboxes, scores, class_ids, frame):
        # Convert to clean lists
        bboxes = np.array(bboxes, dtype=float).tolist()
        scores = np.array(scores, dtype=float).tolist()
        class_ids = np.array(class_ids, dtype=int).tolist()

        detections = [
            [[float(x1), float(y1), float(x2), float(y2)], float(score), int(cls)]
            for (x1, y1, x2, y2), score, cls in zip(bboxes, scores, class_ids)
        ]

        if not detections:
            return np.empty((0, 7))

        tracks = self.tracker.update_tracks(detections, frame=frame)

        results = []
        for t in tracks:
            if not t.is_confirmed() or t.time_since_update > 0:
                continue

            ltrb = t.to_ltrb()
            if ltrb is None or len(ltrb) != 4:
                continue

            results.append([
                float(ltrb[0]),
                float(ltrb[1]),
                float(ltrb[2]),
                float(ltrb[3]),
                int(t.track_id),
                int(getattr(t, "det_class", 0)),
                float(getattr(t, "det_conf", 1.0))
            ])

        return np.array(results, dtype=float)
