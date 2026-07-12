import cv2
import os
import json
import shutil
import time
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple

from shared.utils.detector.bbox_handling_utils import hex_to_bgr, rescale_bbox, rescale_detections
from shared.utils.camera.frame_draw_utils import draw_timestamp, open_video_writer
from shared.utils.detector.zone_geom_utils import to_pixel_polygon
from shared.core.setting import COLOR_MAP, JPEG_QUALITY, SAVE_VIDEO, DRAW_SKELETON, PPE_OK_RATIO_THRESHOLD, MIN_SAMPLE_FRAMES
from shared.core.paths import DATA_ROOT, DATA_ROOT_HOST, ensure_dirs

def _to_host_path(path: str) -> str:
    """Replace DATA_ROOT prefix with DATA_ROOT_HOST for paths stored in SQL."""
    if not path:
        return path
    data_root_str = str(DATA_ROOT)
    host_root_str = str(DATA_ROOT_HOST)
    if path.startswith(data_root_str):
        rel = path[len(data_root_str):]
        if "\\" in host_root_str:
            rel = rel.replace("/", "\\")
        return host_root_str + rel
    return path


# COCO-17 skeleton limb connections (keypoint index pairs)
_SKELETON_LIMBS = [
    (0, 1), (0, 2), (1, 3), (2, 4),    # head
    (5, 6),                              # shoulders
    (5, 7), (7, 9),                      # left arm
    (6, 8), (8, 10),                     # right arm
    (5, 11), (6, 12), (11, 12),          # torso
    (11, 13), (13, 15),                  # left leg
    (12, 14), (14, 16),                  # right leg
]
_LIMB_COLOR = (0, 215, 255)   # BGR: gold/yellow
_KP_COLOR   = (255, 255, 255) # white dots


class FrameSaver:
    def __init__(
        self,
        interval_sec: float = 1.0,
        camera_id: str = "",
        repo=None,
    ):
        ensure_dirs()

        self.base_output_dir      = DATA_ROOT
        self.interval_sec         = interval_sec
        self.last_saved_ts        = 0.0    # wall-clock throttle (RTSP)
        self.last_saved_video_sec = -1.0   # video-position throttle (local file)

        self.camera_id = camera_id
        self.repo      = repo   # PpeLogRepository | None

        self.session_dir  = None
        self.raw_dir      = None
        self.boxed_dir    = None
        self.result_path  = None
        self.live_log_path: Optional[str] = None

        self.results: List[Dict] = []

        self.video_writer = None
        self.video_path   = None
        self.video_fps    = 10

        # Raw per-frame records accumulated during inference (no bboxes drawn yet).
        # Consumed by draw_and_finalize() at session end.
        self._raw_results: List[Dict] = []

        # Per-session person tracking accumulator
        # { track_id: { first_seen, last_seen, frame_count, head_ok, head_ng,
        #               hand_ok, hand_ng, face_ok, face_ng,
        #               violation_frames, violation_types_seen } }
        self.track_accum: Dict[int, Dict] = {}

        # DB session state (reset per session)
        self.run_log_id:             Optional[int]      = None
        self.session_start_time:     Optional[datetime] = None
        self.area_name:              str                = ""
        self.total_frames_saved:     int                = 0
        self.total_violation_frames: int                = 0
        self.first_violation_time:   Optional[datetime] = None

        # Saved frame dimensions (populated on first save, used during summarize)
        self._saved_frame_hw: Optional[Tuple[int, int]] = None

        # Zone polygons from CV_CameraZone: list of polygons, each a list of
        # (x_norm, y_norm) tuples [0–1]. Set by DetectionManager at session start.
        self.zone_polygons: List[List[Tuple[float, float]]] = []

    # --------------------------- Session lifecycle ---------------------------

    def start_session(self, session_id: str, area_name: str = ""):
        self.session_dir = os.path.join(self.base_output_dir, session_id)
        self.raw_dir     = os.path.join(self.session_dir, "raw")
        self.boxed_dir   = os.path.join(self.session_dir, "boxed")
        self.result_path = os.path.join(self.session_dir, "result_detected.json")

        os.makedirs(self.raw_dir,   exist_ok=True)
        os.makedirs(self.boxed_dir, exist_ok=True)

        self.results              = []
        self._raw_results         = []
        self.last_saved_ts        = 0.0
        self.last_saved_video_sec = -1.0
        self.track_accum          = {}
        self.live_log_path        = os.path.join(self.session_dir, "live_results.jsonl")

        self.video_path   = os.path.join(self.session_dir, "detections.mp4")
        self.video_writer = None

        # DB state reset
        self.area_name              = area_name or self.camera_id or session_id
        self.session_start_time     = datetime.now()
        self.total_frames_saved     = 0
        self.total_violation_frames = 0
        self.first_violation_time   = None
        self.run_log_id             = None
        self._saved_frame_hw        = None

        try:
            with open(self.result_path, "w", encoding="utf-8") as f:
                json.dump([], f, indent=2)
        except Exception as e:
            print(f"[FrameSaver] start_session write error: {e}")

        if self.repo:
            try:
                self.run_log_id = self.repo.insert_run_log(
                    camera_id=self.camera_id,
                    session_id=session_id,
                    session_dir=_to_host_path(self.session_dir),
                    start_time=self.session_start_time,
                )
            except Exception as e:
                print(f"[FrameSaver] DB insert_run_log error: {e}")

    def end_session(self, end_time: Optional[datetime] = None):
        end_time = end_time or datetime.now()

        # -- Draw bboxes on raw frames -> produce boxed images + video + JSON --
        try:
            self.draw_and_finalize()
        except Exception as e:
            print(f"[FrameSaver] draw_and_finalize error: {e}")

        # Write per-person track summary for the session
        track_summary = self._build_track_summary()
        if self.session_dir and track_summary:
            summary_path = os.path.join(self.session_dir, "track_summary.json")
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(track_summary, f, indent=2, ensure_ascii=False)

        # Person-based violation counts - low-sample persons are excluded (no verdict assigned).
        total_persons     = sum(1 for t in track_summary if t["frame_count"] >= MIN_SAMPLE_FRAMES)
        violating_persons = sum(
            1 for t in track_summary
            if t["frame_count"] >= MIN_SAMPLE_FRAMES and t["is_violation"]
        )

        # DB: update RunLog status -> 'completed', insert ViolationSummary
        if self.repo and self.run_log_id is not None:
            try:
                self.repo.update_run_log(
                    run_log_id=self.run_log_id,
                    end_time=end_time,
                    status="completed",
                    total_frames=self.total_frames_saved,
                    total_violations=violating_persons,
                    video_path=_to_host_path(self.video_path) if SAVE_VIDEO else None,
                )
            except Exception as e:
                print(f"[FrameSaver] DB update_run_log error: {e}")

            try:
                all_violations: set = set()
                for t in track_summary:
                    all_violations.update(t.get("main_violations", []))
                main_viol_str = ",".join(sorted(all_violations)) if all_violations else None

                start = self.session_start_time or end_time
                self.repo.insert_violation_summary(
                    run_log_id=self.run_log_id,
                    area_name=self.area_name,
                    monitor_date=start.date(),
                    time_from=start.time(),
                    time_to=end_time.time(),
                    total_detections=total_persons,
                    violation_count=violating_persons,
                    violation_datetime=self.first_violation_time,
                    main_violation_behavior=main_viol_str,
                )
            except Exception as e:
                print(f"[FrameSaver] DB insert_violation_summary error: {e}")

            # Summarize representative images per person -> Db_PPE_ImagePath
            self._summarize_session_to_db()

        # Cleanup: delete raw frames and per-frame boxed images (keep person_*.jpg)
        _cleanup_session(self.raw_dir, self.boxed_dir)

        self.session_dir  = None
        self.raw_dir      = None
        self.boxed_dir    = None
        self.result_path  = None
        self.live_log_path = None
        self.track_accum  = {}
        self._raw_results = []

        self.run_log_id             = None
        self.session_start_time     = None
        self.total_frames_saved     = 0
        self.total_violation_frames = 0
        self.first_violation_time   = None
        self._saved_frame_hw        = None

    # --------------------------- Tracking accumulation -----------------------

    def accumulate_persons(
        self,
        person_violations: List[Dict],
        track_zone_map: Optional[Dict] = None,
        raised_tids: Optional[set] = None,
    ):
        """
        Update per-session track summary with violation data from the current frame.
        Call this every frame that has tracked persons (whether or not the frame is saved).

        Args:
            person_violations: per-person violation dicts from evaluate_violations().
            track_zone_map: optional {track_id: zone_polygon} for zone association.
            raised_tids: set of track_ids where the person had their hand raised this
                frame. When provided, PPE stats (head/hand/face ok/ng) are counted
                only for raised persons; frame_count and zone_polygon update for all.
        """
        if not self.session_dir:
            return

        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        for pv in person_violations:
            tid = pv["track_id"]

            if tid not in self.track_accum:
                self.track_accum[tid] = {
                    "track_id":             tid,
                    "first_seen":           ts,
                    "last_seen":            ts,
                    "frame_count":          0,
                    "head_ok":              0,
                    "head_ng":              0,
                    "hand_ok":              0,
                    "hand_ng":              0,
                    "face_ok":              0,
                    "face_ng":              0,
                    "violation_frames":     0,
                    "violation_types_seen": [],
                    "zone_polygon":         None,  # zone this person is associated with
                }

            # Update zone association (use most recent zone seen for this track)
            if track_zone_map and tid in track_zone_map:
                self.track_accum[tid]["zone_polygon"] = track_zone_map[tid]

            acc = self.track_accum[tid]
            acc["last_seen"]   = ts
            acc["frame_count"] += 1

            if pv.get("head") == "head_hat":
                acc["head_ok"] += 1
            elif pv.get("head") == "head_bare":
                acc["head_ng"] += 1

            if pv.get("hands") == "hand_glove":
                acc["hand_ok"] += 1
            elif pv.get("hands") == "hand_bare":
                acc["hand_ng"] += 1

            if pv.get("face") == "face_mask":
                acc["face_ok"] += 1
            elif pv.get("face") == "face_bare":
                acc["face_ng"] += 1

            if pv.get("is_violation"):
                acc["violation_frames"] += 1
                for v in pv.get("violations", []):
                    if v not in acc["violation_types_seen"]:
                        acc["violation_types_seen"].append(v)

    def _build_track_summary(self) -> List[Dict]:
        """Derive final per-person stats from accumulated counters."""
        result = []
        for acc in self.track_accum.values():
            dominant_head = (
                "head_hat"  if acc["head_ok"] >= acc["head_ng"] and acc["head_ok"] > 0
                else "head_bare" if acc["head_ng"] > 0
                else None
            )
            dominant_hands = (
                "hand_glove" if acc["hand_ok"] >= acc["hand_ng"] and acc["hand_ok"] > 0
                else "hand_bare" if acc["hand_ng"] > 0
                else None
            )
            dominant_face = (
                "face_mask" if acc["face_ok"] >= acc["face_ng"] and acc["face_ok"] > 0
                else "face_bare" if acc["face_ng"] > 0
                else None
            )

            main_violations = []
            if dominant_head  == "head_bare":  main_violations.append("head_bare")
            if dominant_hands == "hand_bare":  main_violations.append("hand_bare")
            if dominant_face  == "face_bare":  main_violations.append("face_bare")

            result.append({
                "track_id":           acc["track_id"],
                "first_seen":         acc["first_seen"],
                "last_seen":          acc["last_seen"],
                "frame_count":        acc["frame_count"],
                "head_ok_frames":     acc["head_ok"],
                "head_ng_frames":     acc["head_ng"],
                "hand_ok_frames":     acc["hand_ok"],
                "hand_ng_frames":     acc["hand_ng"],
                "face_ok_frames":     acc["face_ok"],
                "face_ng_frames":     acc["face_ng"],
                "violation_frames":   acc["violation_frames"],
                "dominant_head":      dominant_head,
                "dominant_hands":     dominant_hands,
                "dominant_face":      dominant_face,
                "is_violation":       bool(main_violations),
                "main_violations":    main_violations,
            })

        result.sort(key=lambda x: x["track_id"])
        return result

    # --------------------------- Lazy BBox writing ---------------------------

    def save_raw_frame(
        self,
        frame_id: int,
        frame,
        video_ms: Optional[float] = None,
    ) -> Optional[str]:
        """
        Save raw frame to disk immediately without running any inference.
        Called in real-time by DetectionManager as frames arrive from the camera.

        Applies interval throttle (self.interval_sec) to limit storage usage.
        For local video files, video_ms (position in video in milliseconds) is used
        for both throttling and the frame filename - so fast reads produce correctly
        spaced timestamps matching the original video timeline.
        For RTSP streams (video_ms=None), wall-clock time is used as before.

        Returns the saved filename (timestamp.jpg), or None if throttled/skipped.
        """
        if not self.session_dir:
            return None

        if video_ms is not None:
            # Local file: throttle and timestamp by video position.
            video_sec = video_ms / 1000.0
            if video_sec - self.last_saved_video_sec < self.interval_sec:
                return None
            self.last_saved_video_sec = video_sec
            frame_dt = (self.session_start_time or datetime.now()) + timedelta(milliseconds=video_ms)
            ts = frame_dt.strftime("%Y%m%d_%H%M%S_%f")
        else:
            # RTSP / live stream: wall-clock throttle.
            now = time.time()
            if now - self.last_saved_ts < self.interval_sec:
                return None
            self.last_saved_ts = now
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        # -- Resize to 50% for storage efficiency -----------------------------
        scale = 0.5
        frame_small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        resized_h, resized_w = frame_small.shape[:2]

        if self._saved_frame_hw is None:
            self._saved_frame_hw = (resized_h, resized_w)

        # -- Save raw frame (no annotations) ----------------------------------
        raw_filename = f"{ts}.jpg"
        raw_path     = os.path.join(self.raw_dir, raw_filename)
        cv2.imwrite(raw_path, frame_small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

        self.total_frames_saved += 1
        return raw_filename

    def append_raw_result(
        self,
        frame_id: int,
        timestamp: str,
        raw_image: str,
        detections: List[Dict],
        persons: List[Dict],
        skeletons: Optional[List[Dict]] = None,
        raised_tids: Optional[set] = None,
    ) -> None:
        """
        Record detection results for a raw frame after batch inference.
        Called by DetectionManager during post-session processing.
        Populated _raw_results is consumed by draw_and_finalize() at session end.

        Args:
            raised_tids: set of track_ids where the person had hand raised this frame.
        """
        self._raw_results.append({
            "frame_id":   frame_id,
            "timestamp":  timestamp,
            "raw_image":  raw_image,
            "detections": detections,
            "persons":    persons,
            "skeletons":  skeletons or [],
            "raised_tids": raised_tids or set(),
        })

    def _write_live_batch(self, records: list) -> None:
        """
        Append batch detection records to live_results.jsonl (1 JSON line per frame).
        Chạy trong thread pool qua asyncio.to_thread - không block event loop.
        """
        if not self.live_log_path or not records:
            return
        try:
            with open(self.live_log_path, "a", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False, default=list) + "\n")
        except Exception as e:
            print(f"[FrameSaver] live_batch write error: {e}")

    def draw_and_finalize(self) -> None:
        """
        Draw bboxes on every saved raw frame, produce boxed images and an MP4
        video, and write result_detected.json.

        Iterates ALL files in raw_dir (not just inference results) so the video
        contains every captured frame. Boxed images are saved only for frames
        that have inference results.

        Sets self.results so that _build_track_summary() and
        _summarize_session_to_db() can reference the correct image filenames.
        Called once at the start of end_session().
        """
        self.results = []

        if not self.raw_dir or not os.path.isdir(self.raw_dir):
            return

        # Build lookup: timestamp_key -> inference record
        result_lookup = {rec["timestamp"]: rec for rec in self._raw_results}

        # Iterate ALL raw files sorted by timestamp
        raw_files = sorted(
            f for f in os.listdir(self.raw_dir)
            if f.endswith(".jpg") and not f.startswith("person_")
        )

        for raw_filename in raw_files:
            ts       = raw_filename.replace(".jpg", "")
            raw_path = os.path.join(self.raw_dir, raw_filename)

            frame = cv2.imread(raw_path)
            if frame is None:
                continue

            if SAVE_VIDEO:
                self._init_video_writer(frame.shape)

            rec              = result_lookup.get(ts)
            detections_small = rec["detections"]  if rec else []
            persons_small    = rec["persons"]     if rec else []
            skeletons_small  = rec["skeletons"]   if rec else []
            raised_tids_set  = rec["raised_tids"] if rec else set()

            # Chỉ giữ người NG để vẽ và lưu
            ng_persons   = [p for p in persons_small if p.get("is_violation")]
            ng_tids      = {p["track_id"] for p in ng_persons}
            ng_skeletons = [s for s in skeletons_small if s.get("track_id") in ng_tids]

            boxed = self._draw_boxes(frame.copy(), detections_small)
            if ng_persons:
                boxed = self._draw_person_tracks(boxed, ng_persons)
            if ng_skeletons:
                boxed = self._draw_skeleton(boxed, ng_skeletons)
            for zp in self.zone_polygons:
                boxed = self._draw_zone(boxed, zp)

            ts_text = datetime.strptime(ts, "%Y%m%d_%H%M%S_%f").strftime(
                "%Y-%m-%d %H:%M:%S.%f"
            )[:-3]
            boxed = self._draw_timestamp(boxed, ts_text)

            if SAVE_VIDEO and self.video_writer:
                self.video_writer.write(boxed)

            # Chỉ lưu ảnh và ghi results cho frame có người NG
            if rec and ng_persons:
                img_filename = f"{ts}.jpg"
                img_path     = os.path.join(self.boxed_dir, img_filename)
                cv2.imwrite(img_path, boxed, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

                self.results.append({
                    "timestamp":   ts,
                    "image":       img_filename,
                    "video":       "detections.mp4" if SAVE_VIDEO else None,
                    "detections":  detections_small,
                    "persons":     ng_persons,
                    "raised_tids": list(raised_tids_set),
                })

        if self.video_writer:
            self.video_writer.release()
            self.video_writer = None

        if self.result_path:
            with open(self.result_path, "w", encoding="utf-8") as f:
                json.dump(self.results, f, indent=2)

    # --------------------------- Session summarize ----------------------------

    def _summarize_session_to_db(self):
        """
        For each tracked person (track_id) in this session:
          - If >= _MIN_SAMPLE_FRAMES: compute OK/NG verdict, select the single best
            frame (closest to the zone center), then save 1 bbox crop + 1 raw crop,
            both cropped to the person's associated camera zone.
          - If < _MIN_SAMPLE_FRAMES: save 1 bbox crop labeled warning_low_sample.
          - Each zone crop uses the zone_polygon stored in track_accum for that track_id.
          - Insert rows into Db_PPE_ImagePath and update RunLog status -> 'summarized'.
        """
        if not self.repo or self.run_log_id is None or not self.results:
            return

        # -- Resolve saved image dimensions ------------------------------------
        if self._saved_frame_hw:
            img_h, img_w = self._saved_frame_hw
        else:
            img_h, img_w = 0, 0
            for rec in self.results:
                test_path = os.path.join(self.boxed_dir or "", rec.get("image", ""))
                if os.path.isfile(test_path):
                    tmp = cv2.imread(test_path)
                    if tmp is not None:
                        img_h, img_w = tmp.shape[:2]
                        break
            if img_w == 0:
                return

        # -- Build per-track frame list from saved results ---------------------
        track_frames: Dict[int, List[Dict]] = {}
        for rec in self.results:
            img_name    = rec.get("image", "")
            raised_tids = rec.get("raised_tids", set())
            for p in rec.get("persons", []):
                tid  = p.get("track_id")
                bbox = p.get("bbox", [])
                if tid is None or not bbox or len(bbox) != 4:
                    continue
                track_frames.setdefault(tid, []).append({
                    "image":        img_name,   # timestamp.jpg - same name in raw/ and boxed/
                    "bbox":         bbox,
                    "is_violation": p.get("is_violation", False),
                    "violations":   p.get("violations", []),
                    "hand_raised":  tid in raised_tids,
                })

        def _save_zone_or_person_crop(
            src_path: str, out_path: str, bbox: list, zone_poly: Optional[List]
        ) -> bool:
            """Crop to zone if available, else fall back to person crop."""
            if zone_poly:
                return self._crop_zone(src_path, zone_poly, out_path)
            return self._crop_person(src_path, bbox, out_path)

        # -- Build image rows --------------------------------------------------
        image_rows = []

        for tid, frames in track_frames.items():
            acc       = self.track_accum.get(tid, {})
            zone_poly = acc.get("zone_polygon")

            if not frames:
                continue

            def ok_ratio(ok_k: str, ng_k: str) -> float:
                ok = acc.get(ok_k, 0)
                ng = acc.get(ng_k, 0)
                # No observations (e.g. person never raised hand) -> not a violation.
                return ok / (ok + ng) if (ok + ng) > 0 else 1.0

            head_ok = ok_ratio("head_ok", "head_ng") >= PPE_OK_RATIO_THRESHOLD
            hand_ok = ok_ratio("hand_ok", "hand_ng") >= PPE_OK_RATIO_THRESHOLD
            face_ok = ok_ratio("face_ok", "face_ng") >= PPE_OK_RATIO_THRESHOLD

            violations    = []
            if not head_ok: violations.append("head_bare")
            if not hand_ok: violations.append("hand_bare")
            if not face_ok: violations.append("face_bare")
            violation_str = ",".join(violations) if violations else None

            is_person_ok = head_ok and hand_ok and face_ok
            img_type     = "ok" if is_person_ok else "ng"

            if is_person_ok:
                # Ưu tiên: raised + không vi phạm -> không vi phạm -> raised -> bất kỳ
                ok_pool = [f for f in frames if not f["is_violation"]] or frames
                raised_ok = [f for f in ok_pool if f["hand_raised"]]
                best_frame = (raised_ok or ok_pool)[0]
            else:
                # Ưu tiên: raised + đủ tất cả class NG -> đủ tất cả class NG
                #          -> raised + nhiều class NG nhất -> bất kỳ
                target_set = set(violations)
                raised_full = [
                    f for f in frames
                    if f["hand_raised"] and target_set <= set(f["violations"])
                ]
                if raised_full:
                    best_frame = raised_full[0]
                else:
                    full_match = [f for f in frames if target_set <= set(f["violations"])]
                    if full_match:
                        best_frame = full_match[0]
                    else:
                        # Fallback: raised + nhiều class NG khớp nhất, tie-break = raised trước
                        best_frame = max(
                            frames,
                            key=lambda f: (len(target_set & set(f["violations"])), f["hand_raised"]),
                        )

            src_boxed = os.path.join(self.boxed_dir, best_frame["image"])
            src_raw   = os.path.join(self.raw_dir,   best_frame["image"])

            # -- 1. Bbox (annotated) summary image -----------------------------
            if os.path.isfile(src_boxed):
                out_boxed_name = f"person_{tid}_{img_type}_boxed.jpg"
                out_boxed_path = os.path.join(self.boxed_dir, out_boxed_name)
                if _save_zone_or_person_crop(src_boxed, out_boxed_path, best_frame["bbox"], zone_poly):
                    image_rows.append((
                        self.run_log_id,
                        None,
                        img_type,
                        out_boxed_name,
                        _to_host_path(out_boxed_path),
                        violation_str,
                        _to_host_path(self.boxed_dir),
                    ))

            # -- 2. Raw (unannotated) summary image ----------------------------
            if os.path.isfile(src_raw):
                out_raw_name = f"person_{tid}_{img_type}_raw.jpg"
                out_raw_path = os.path.join(self.boxed_dir, out_raw_name)
                if _save_zone_or_person_crop(src_raw, out_raw_path, best_frame["bbox"], zone_poly):
                    image_rows.append((
                        self.run_log_id,
                        None,
                        f"{img_type}_raw",
                        out_raw_name,
                        _to_host_path(out_raw_path),
                        violation_str,
                        _to_host_path(self.boxed_dir),
                    ))

        # -- Commit to DB in one transaction -----------------------------------
        try:
            self.repo.summarize_run_log(self.run_log_id, image_rows)
        except Exception as e:
            print(f"[FrameSaver] DB summarize_run_log error: {e}")

    # --------------------------- Image helpers --------------------------------

    def _crop_person(
        self,
        src_path: str,
        bbox: list,
        out_path: str,
        pad: float = 0.15,
    ) -> bool:
        """
        Load src_path, crop to bbox (with padding), save to out_path.
        Returns True on success.
        """
        img = cv2.imread(src_path)
        if img is None:
            return False

        h, w = img.shape[:2]
        x1, y1, x2, y2 = map(int, bbox)

        pw = int((x2 - x1) * pad)
        ph = int((y2 - y1) * pad)
        x1 = max(0, x1 - pw)
        y1 = max(0, y1 - ph)
        x2 = min(w - 1, x2 + pw)
        y2 = min(h - 1, y2 + ph)

        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            return False

        cv2.imwrite(out_path, crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        return True

    def _draw_zone(self, frame, zone_polygon: List[Tuple[float, float]]):
        """Draw the monitored zone boundary in yellow on the frame."""
        h, w = frame.shape[:2]
        pts  = to_pixel_polygon(zone_polygon, h, w).astype(np.int32)
        cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 255), thickness=2)
        return frame

    def _crop_zone(
        self,
        src_path: str,
        zone_polygon: List[Tuple[float, float]],
        out_path: str,
    ) -> bool:
        """
        Load src_path, crop to the bounding rect of zone_polygon, save to out_path.
        Zone coords are normalized [0, 1] relative to image dimensions.
        Returns True on success.
        """
        img = cv2.imread(src_path)
        if img is None:
            return False

        h, w = img.shape[:2]
        pts  = to_pixel_polygon(zone_polygon, h, w)
        xs, ys = pts[:, 0], pts[:, 1]
        x1, x2 = max(0, int(xs.min())), min(w - 1, int(xs.max()))
        y1, y2 = max(0, int(ys.min())), min(h - 1, int(ys.max()))

        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            return False

        cv2.imwrite(out_path, crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        return True

    # --------------------------- Drawing helpers -----------------------------

    def _draw_boxes(self, frame, detections):
        h, w = frame.shape[:2]

        for d in detections:
            bbox = d.get("bbox")
            if not bbox or len(bbox) != 4:
                continue

            x1, y1, x2, y2 = map(int, bbox)
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w - 1))
            y2 = max(0, min(y2, h - 1))

            label = str(d.get("class_name", "unknown")).lower()
            conf  = float(d.get("confidence", 0.0))

            hex_color = COLOR_MAP.get(label, "#00FF00")
            color     = hex_to_bgr(hex_color)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            text = f"{label} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)

            cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(
                frame, text, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
            )

        return frame

    def _draw_person_tracks(self, frame, persons_small: List[Dict]):
        """
        Overlay tracking info on top of person bboxes.
        Green border = compliant, Red border = violation.
        Label: #<track_id> [NG:<types>]
        """
        h, w = frame.shape[:2]

        for p in persons_small:
            bbox = p.get("bbox")
            if not bbox or len(bbox) != 4:
                continue

            x1, y1, x2, y2 = map(int, bbox)
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w - 1))
            y2 = max(0, min(y2, h - 1))

            is_viol  = p.get("is_violation", False)
            tid      = p.get("track_id", 0)
            viols    = p.get("violations", [])

            color = (0, 0, 220) if is_viol else (0, 200, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

            label_parts = [f"#{tid}"]
            if viols:
                short = "+".join(v.split("_")[0] for v in viols)
                label_parts.append(f"NG:{short}")

            label = " ".join(label_parts)

            font_scale = 0.55
            thickness  = 2
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)

            lx = x1
            ly = y1 + th + 8

            cv2.rectangle(frame, (lx, ly - th - 4), (lx + tw + 4, ly + 2), color, -1)
            cv2.putText(
                frame, label, (lx + 2, ly),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness,
            )

        return frame

    def _draw_skeleton(self, frame: np.ndarray, skeletons: List[Dict]) -> np.ndarray:
        """
        Draw COCO-17 pose skeleton (keypoints + limbs) for each person.
        Only called when DRAW_SKELETON = True.
        Each skeleton dict: {"track_id": int, "keypoints": [[x,y]|None, ...] (17 pts)}.
        """
        for sk in skeletons:
            kps = sk.get("keypoints")
            if not kps or len(kps) < 11:
                continue
            for a, b in _SKELETON_LIMBS:
                if a >= len(kps) or b >= len(kps):
                    continue
                if kps[a] is None or kps[b] is None:
                    continue
                cv2.line(
                    frame,
                    (int(kps[a][0]), int(kps[a][1])),
                    (int(kps[b][0]), int(kps[b][1])),
                    _LIMB_COLOR, 2, cv2.LINE_AA,
                )
            for pt in kps:
                if pt is None:
                    continue
                cv2.circle(frame, (int(pt[0]), int(pt[1])), 3, _KP_COLOR, -1)
        return frame

    def _init_video_writer(self, frame_shape):
        if self.video_writer is not None:
            return
        self.video_writer = open_video_writer(self.video_path, self.video_fps, frame_shape[:2])

    def _draw_timestamp(self, frame, ts_text: str):
        return draw_timestamp(frame, ts_text)


# --------------------------- Module helpers -----------------------------------

def _cleanup_session(raw_dir: Optional[str], boxed_dir: Optional[str]) -> None:
    """
    Remove temporary files after a session is fully summarized:
      - Entire raw/ directory (all captured raw frames).
      - Per-frame {timestamp}.jpg files from boxed/ (keep person_*.jpg and video/JSON).
    """
    if raw_dir and os.path.isdir(raw_dir):
        shutil.rmtree(raw_dir, ignore_errors=True)

    if boxed_dir and os.path.isdir(boxed_dir):
        for fname in os.listdir(boxed_dir):
            if fname.endswith(".jpg") and not fname.startswith("person_"):
                try:
                    os.remove(os.path.join(boxed_dir, fname))
                except OSError:
                    pass
