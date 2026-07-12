"""
DetectionManager - điều phối capture và inference song song cho PPE camera.

Kiến trúc:
  _process_camera  (per camera) - capture loop:
      • Nhận frame từ frame_queue, lưu raw ra disk (throttle 1fps).
      • Forward filename vào inference_queue (asyncio.Queue).
      • Khi nhận sentinel (session end): đặt _SENTINEL_SESSION_END vào queue,
        chờ inference_done_event, rồi gọi saver.end_session().

  _inference_loop  (per camera) - inference loop (song song với capture):
      • Buffer filenames từ inference_queue thành batch.
      • Flush khi buffer đủ BATCH_SIZE hoặc sau PPE_INFER_FLUSH_SEC giây.
      • Mỗi batch: detect -> track -> zone -> pose -> PPE -> evaluate -> accumulate.
      • Sau mỗi batch: kiểm tra alert conditions, gọi AlertManager (fire-and-forget).
      • Khi nhận _SENTINEL_SESSION_END: drain buffer, set inference_done_event.
      • Khi nhận _SENTINEL_STOP: drain buffer và thoát.

PersonTracker và MotionTracker được reset tại đầu mỗi session (trong
_process_camera), không phải tại đầu inference - đảm bảo track ID liên tục
xuyên suốt session dù inference chạy theo batch.
"""

import os
import asyncio
from datetime import datetime
from typing import Optional

import cv2
import numpy as np

from shared.utils.detector.zone_geom_utils import point_in_zone, to_pixel_polygon, shrink_polygon
from shared.core.paths import to_host_path
from shared.core.setting import (
    BATCH_SIZE,
    PPE_ZONE_INNER_RATIO,
    MOTION_MAX_DISPLACEMENT_PX,
    MOTION_HISTORY_LEN,
    PPE_INFER_QUEUE_SIZE,
    PPE_INFER_FLUSH_SEC,
    PPE_FRAME_INTERVAL_SEC,
    PPE_SKIP_HAND_RAISE,
)
from shared.core.shared_state import shared_state_registry
from shared.utils.camera.frame_saver_utils import FrameSaver
from shared.utils.camera.person_tracker import PersonTracker
from shared.utils.camera.motion_tracker import MotionTracker
from shared.utils.camera.violation_evaluator import evaluate_violations
from shared.interface.detector.base_detector_interface import BaseDetector
from shared.repository.ssms.ppe_log_repo import ppe_log_repository
from shared.manager.detection.alert_manager import alert_manager

# Sentinel objects - dùng identity check (item is _SENTINEL_*) trong inference loop.
_SENTINEL_SESSION_END = object()
_SENTINEL_STOP        = object()


class DetectionManager:
    def __init__(self, camera_ids: list[str], detector: BaseDetector):
        self.running    = True
        self.camera_ids = camera_ids
        self.detector   = detector

        self.frame_savers = {
            # interval_sec=1.0: lưu 1 raw frame mỗi giây.
            cam_id: FrameSaver(interval_sec=PPE_FRAME_INTERVAL_SEC, camera_id=cam_id, repo=ppe_log_repository)
            for cam_id in camera_ids
        }

        # OC-Sort tracker per camera. Reset tại session start (không phải infer start).
        self.trackers = {
            cam_id: PersonTracker()
            for cam_id in camera_ids
        }

        # MotionTracker mỗi camera - phát hiện ID collision do OC-Sort ghép nhầm.
        # Reset cùng lúc với tracker (đầu mỗi session).
        self.motion_trackers = {
            cam_id: MotionTracker(
                max_displacement_px=MOTION_MAX_DISPLACEMENT_PX,
                history_len=MOTION_HISTORY_LEN,
            )
            for cam_id in camera_ids
        }

        # Per-camera queue: capture -> inference. Item: (fname, session_id) | sentinel.
        self.inference_queues: dict[str, asyncio.Queue] = {}

        # Event: set bởi _inference_loop khi drain xong một session.
        # _process_camera await trước khi gọi saver.end_session().
        self.inference_done_events: dict[str, asyncio.Event] = {}

    # -- Helpers khởi tạo queue/event (gọi trong start() sau loop đã chạy) -----

    def _init_per_camera(self, camera_id: str) -> None:
        """Khởi tạo inference_queue và done_event cho một camera."""
        self.inference_queues[camera_id]     = asyncio.Queue(maxsize=PPE_INFER_QUEUE_SIZE)
        self.inference_done_events[camera_id] = asyncio.Event()

    # ----------------------------------- Capture loop ------------------------

    async def _process_camera(self, camera_id: str) -> None:
        """
        Consumes frames from the camera queue, saves raw frames to disk, and
        forwards saved filenames to inference_queue for parallel processing.

        On session end sentinel: signals inference loop and waits for drain
        before calling saver.end_session() (which draws bboxes + writes DB).
        """
        state    = shared_state_registry.get(camera_id)
        saver    = self.frame_savers[camera_id]
        tracker  = self.trackers[camera_id]
        mt       = self.motion_trackers[camera_id]
        iq       = self.inference_queues[camera_id]
        done_evt = self.inference_done_events[camera_id]
        current_session: Optional[str] = None

        saver.zone_polygons = state.zone_polygons

        async def _end_current_session(end_time: datetime) -> None:
            """Drain inference, finalise session, reset session state."""
            nonlocal current_session
            await iq.put(_SENTINEL_SESSION_END)
            try:
                await asyncio.wait_for(done_evt.wait(), timeout=60.0)
            except asyncio.TimeoutError:
                print(f"[DetectionManager:{camera_id}] inference drain timeout - forcing session end")
            done_evt.clear()
            saver.end_session(end_time=end_time)
            current_session = None

        while self.running:
            try:
                frame_id, frame, session_id, video_ms = await asyncio.wait_for(
                    state.frame_queue.get(), timeout=1.0
                )
            except asyncio.TimeoutError:
                continue

            # -- Sentinel: session ended ---------------------------------------
            if frame is None:
                if current_session:
                    print(f"[DetectionManager:{camera_id}] session end - draining inference")
                    await _end_current_session(datetime.now())
                continue

            # -- Session boundary ----------------------------------------------
            if session_id != current_session:
                if current_session:
                    # Unexpected mid-session switch
                    await _end_current_session(datetime.now())

                saver.start_session(session_id, area_name=camera_id)
                # Reset trackers at session START (guarantees continuous IDs
                # throughout the session regardless of batch boundaries).
                tracker.reset()
                mt.reset()
                current_session = session_id

            # -- Save raw frame (no inference here) ----------------------------
            fname = saver.save_raw_frame(frame_id, frame, video_ms=video_ms)

            if fname:
                # Forward to inference loop. Blocking put provides backpressure:
                # if inference queue is full, capture naturally slows down.
                await iq.put((fname, session_id))

            await asyncio.sleep(0)

        # Running flag cleared - finalise any active session before exit.
        if current_session:
            await _end_current_session(datetime.now())

        # Signal inference loop to stop after current session is drained.
        await iq.put(_SENTINEL_STOP)

    # ----------------------------------- Inference loop ----------------------

    async def _inference_loop(self, camera_id: str) -> None:
        """
        Parallel task consuming filenames from inference_queue.

        Buffers items until BATCH_SIZE reached or PPE_INFER_FLUSH_SEC timeout,
        then runs the full inference pipeline (detect -> track -> pose -> PPE ->
        evaluate -> accumulate). Checks alert conditions after each batch.

        Lifecycle:
          _SENTINEL_SESSION_END -> drain buffer, set inference_done_event, continue
          _SENTINEL_STOP        -> drain buffer, exit
        """
        saver    = self.frame_savers[camera_id]
        tracker  = self.trackers[camera_id]
        mt       = self.motion_trackers[camera_id]
        iq       = self.inference_queues[camera_id]
        done_evt = self.inference_done_events[camera_id]

        # buffer: list of (fname, session_id)
        buffer:      list[tuple[str, str]] = []
        frame_seq:   int                   = 0   # per-session index for MotionTracker
        current_sid: str                   = ""  # tracks current session_id for alerts

        async def _flush() -> None:
            nonlocal frame_seq, current_sid
            if not buffer:
                return
            fnames = [f for f, _ in buffer]
            if buffer:
                current_sid = buffer[-1][1]
            try:
                await self._run_inference_batch(
                    camera_id, fnames, current_sid, saver, tracker, mt, frame_seq
                )
            except Exception as e:
                print(f"[DetectionManager:{camera_id}] inference batch error: {e}")
            frame_seq += len(buffer)
            buffer.clear()

        while True:
            try:
                item = await asyncio.wait_for(iq.get(), timeout=PPE_INFER_FLUSH_SEC)
            except asyncio.TimeoutError:
                await _flush()
                continue

            if item is _SENTINEL_SESSION_END:
                await _flush()
                frame_seq = 0   # reset per-session index for next session
                done_evt.set()
                continue        # stay alive for subsequent sessions

            if item is _SENTINEL_STOP:
                await _flush()
                break

            # Regular item: (fname, session_id)
            buffer.append(item)
            if len(buffer) >= BATCH_SIZE:
                await _flush()

    # ----------------------------------- Inference batch ---------------------

    async def _run_inference_batch(
        self,
        camera_id:   str,
        fnames:      list[str],
        session_id:  str,
        saver:       FrameSaver,
        tracker:     PersonTracker,
        mt:          MotionTracker,
        frame_seq_start: int,
    ) -> None:
        """
        Run the full PPE inference pipeline on a list of raw frame filenames.
        Accumulates results into saver.track_accum and saver._raw_results
        (identical semantics to the old _batch_infer_session).
        Fires alert checks after accumulation.
        """
        if not saver.raw_dir:
            return

        if saver._saved_frame_hw:
            saved_h, saved_w = saver._saved_frame_hw
        else:
            return  # dimensions not yet known (no frame saved yet)

        # Load frames from disk.
        frames:      list[np.ndarray] = []
        valid_files: list[str]        = []
        for fname in fnames:
            img = cv2.imread(os.path.join(saver.raw_dir, fname))
            if img is not None:
                frames.append(img)
                valid_files.append(fname)

        if not frames:
            return

        batch_start = frame_seq_start

        # -- Step 1: person detection ------------------------------------------
        try:
            person_det_batch = await self.detector.detect_persons_batch(frames)
        except Exception as e:
            print(f"[DetectionManager:{camera_id}] person detect error: {e}")
            return

        # -- Step 2: track + zone candidates per frame -------------------------
        all_zone_candidates:  list[list[dict]] = []
        track_zone_per_frame: list[dict]       = []

        for fi, (frame, person_dets) in enumerate(zip(frames, person_det_batch)):
            try:
                tracked_raw = tracker.update(person_dets, frame)
                # MotionTracker: detect ID collisions, assign stable final_ids.
                tracked = mt.update(batch_start + fi, tracked_raw)
                for p in tracked:
                    p["track_id"] = p.pop("final_id")
                if saver.zone_polygons:
                    candidates, tz_map = _get_all_zone_candidates(
                        tracked, saver.zone_polygons, saved_w, saved_h
                    )
                else:
                    candidates, tz_map = tracked, {}
                all_zone_candidates.append(candidates)
                track_zone_per_frame.append(tz_map)
            except Exception as e:
                print(f"[DetectionManager:{camera_id}] tracking error: {e}")
                all_zone_candidates.append([])
                track_zone_per_frame.append({})

        # -- Step 3: pose detection --------------------------------------------
        try:
            pose_results_batch = await self.detector.detect_pose_for_persons_batch(
                frames, all_zone_candidates
            )
        except Exception as e:
            print(f"[DetectionManager:{camera_id}] pose detect error: {e}")
            pose_results_batch = [[(False, None)] * len(c) for c in all_zone_candidates]

        pose_raised_batch: list[list[bool]] = [
            [r for r, _ in results] for results in pose_results_batch
        ]
        pose_kps_batch: list[dict] = [
            {
                candidates[pi]["track_id"]: kps
                for pi, (_, kps) in enumerate(results)
                if kps is not None
            }
            for candidates, results in zip(all_zone_candidates, pose_results_batch)
        ]

        # -- Step 4: select 1 per zone (raised-hand preferred) -----------------
        selected_per_frame:         list[list[dict]] = []
        final_track_zone_per_frame: list[dict]       = []

        for candidates, raised_list in zip(all_zone_candidates, pose_raised_batch):
            # PPE_SKIP_HAND_RAISE: bỏ qua điều kiện giơ tay, coi tất cả là raised.
            eff_raised = [True] * len(candidates) if PPE_SKIP_HAND_RAISE else raised_list
            if saver.zone_polygons:
                selected, tz_map = _select_one_per_zone_with_pose(
                    candidates, eff_raised, saver.zone_polygons, saved_w, saved_h
                )
            else:
                selected = candidates if PPE_SKIP_HAND_RAISE else [p for p, r in zip(candidates, raised_list) if r]
                tz_map   = {}
            selected_per_frame.append(selected)
            final_track_zone_per_frame.append(tz_map)

        # -- Step 5: PPE detection ---------------------------------------------
        try:
            ppe_det_batch = await self.detector.detect_ppe_for_persons_batch(
                frames, selected_per_frame
            )
        except Exception as e:
            print(f"[DetectionManager:{camera_id}] ppe detect error: {e}")
            ppe_det_batch = [[] for _ in frames]

        # -- Step 6: evaluate + accumulate + record ----------------------------
        batch_live_records: list[dict] = []
        for i, (fname, frame) in enumerate(zip(valid_files, frames)):
            try:
                person_dets = person_det_batch[i]
                ppe_dets    = ppe_det_batch[i]
                selected    = selected_per_frame[i]
                tz_map      = final_track_zone_per_frame[i]
                kps_map     = pose_kps_batch[i]

                raised_tids: set[int] = {
                    cand["track_id"]
                    for cand, raised in zip(all_zone_candidates[i], pose_raised_batch[i])
                    if raised
                }

                person_violations, accepted_ppe_dets = (
                    evaluate_violations(selected, ppe_dets, kps_map=kps_map)
                    if selected else ([], [])
                )

                # all_dets: person bboxes + only claimed PPE detections (OK-wins applied)
                ppe_only = [d for d in accepted_ppe_dets if d.get("class_name") != "person"]
                all_dets = person_dets + ppe_only

                if person_violations:
                    saver.accumulate_persons(person_violations, tz_map, raised_tids)

                # Lưu skeleton cho tất cả zone candidates (không chỉ selected)
                # để output luôn có skeleton dù người chưa giơ tay.
                skeletons = [
                    {"track_id": p["track_id"], "keypoints": kps_map[p["track_id"]]}
                    for p in all_zone_candidates[i]
                    if p["track_id"] in kps_map
                ]

                has_violation = bool(
                    person_violations and any(p.get("is_violation") for p in person_violations)
                )
                if has_violation:
                    saver.total_violation_frames += 1
                    if saver.first_violation_time is None:
                        try:
                            saver.first_violation_time = datetime.strptime(
                                fname.replace(".jpg", ""), "%Y%m%d_%H%M%S_%f"
                            )
                        except Exception:
                            saver.first_violation_time = datetime.now()

                ts_key = fname.replace(".jpg", "")
                saver.append_raw_result(
                    frame_id=batch_start + i,
                    timestamp=ts_key,
                    raw_image=fname,
                    detections=all_dets,
                    persons=person_violations,
                    skeletons=skeletons,
                    raised_tids=raised_tids,
                )

                batch_live_records.append({
                    "frame_id":    batch_start + i,
                    "timestamp":   ts_key,
                    "raw_image":   fname,
                    "detections":  all_dets,
                    "persons":     person_violations,
                    "skeletons":   skeletons,
                    "raised_tids": list(raised_tids),
                })

                if saver.repo and saver.run_log_id is not None:
                    try:
                        confs         = [d["confidence"] for d in all_dets if d.get("confidence") is not None]
                        detected_cls  = ",".join(sorted({d.get("class_name", "") for d in all_dets})) or None
                        violation_cls = ",".join(sorted({
                            v for p in person_violations for v in p.get("violations", [])
                        })) or None
                        ts_dt = datetime.strptime(ts_key, "%Y%m%d_%H%M%S_%f")
                        saver.repo.insert_detection_log(
                            run_log_id=saver.run_log_id,
                            timestamp=ts_dt,
                            detected_classes=detected_cls,
                            violation_classes=violation_cls,
                            has_violation=has_violation,
                            detection_count=len(all_dets),
                            min_conf=min(confs) if confs else None,
                            max_conf=max(confs) if confs else None,
                        )
                    except Exception as e:
                        print(f"[DetectionManager:{camera_id}] insert_detection_log error: {e}")

            except Exception as e:
                print(f"[DetectionManager:{camera_id}] frame {fname} error: {e}")

        # -- Debug: per-batch progress log ------------------------------------
        _ts_b  = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        _n_cand = sum(len(c) for c in all_zone_candidates)
        _n_sel  = sum(len(s) for s in selected_per_frame)
        _n_viol = sum(
            1 for rec in batch_live_records
            for p in rec.get("persons", [])
            if p.get("is_violation")
        )
        print(
            f"[Infer:{camera_id}] {_ts_b}"
            f" | frames={len(valid_files)} | candidates={_n_cand}"
            f" | selected={_n_sel} | violations={_n_viol}"
        )

        # -- Live JSONL write (fire-and-forget, không block event loop) --------
        if batch_live_records:
            asyncio.create_task(
                asyncio.to_thread(saver._write_live_batch, batch_live_records)
            )

        # -- Build ng_frame_map: ảnh NG gần nhất mỗi track trong batch ---------
        # Dùng ảnh cuối cùng trong batch có vi phạm cho track đó (last-write-wins).
        ng_frame_map: dict[int, dict] = {}
        if saver.raw_dir:
            for rec in batch_live_records:
                img_host = to_host_path(os.path.join(saver.raw_dir, rec["raw_image"]))
                for person in rec.get("persons", []):
                    if person.get("is_violation"):
                        ng_frame_map[person["track_id"]] = {
                            "image_path": img_host,
                            "bbox":       person.get("bbox"),
                            "violations": person.get("violations", []),
                        }

        # -- Alert check after each accumulated batch --------------------------
        alert_manager.check_and_schedule(
            camera_id=camera_id,
            session_id=session_id,
            track_accum=saver.track_accum,
            ng_frame_map=ng_frame_map,
        )

        await asyncio.sleep(0)  # yield to event loop between batches

    # ----------------------------------- Lifecycle ---------------------------

    async def start(self) -> None:
        # Queues and events must be created inside the running event loop.
        for cam_id in self.camera_ids:
            self._init_per_camera(cam_id)

        tasks = []
        for cam_id in self.camera_ids:
            tasks.append(asyncio.create_task(self._process_camera(cam_id)))
            tasks.append(asyncio.create_task(self._inference_loop(cam_id)))
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                print(f"[DetectionManager] task[{i}] crashed: {result!r}")

    def stop(self) -> None:
        self.running = False
        # _process_camera will put _SENTINEL_STOP after finalising its last session.


# -- Module helpers ------------------------------------------------------------

def _get_all_zone_candidates(
    tracked_persons: list,
    zone_polygons: list,
    frame_w: int,
    frame_h: int,
) -> tuple[list, dict]:
    """
    Return ALL tracked persons whose center lies inside any zone polygon.

    Returns:
        candidates    : deduplicated list of persons inside any zone
        track_zone_map: {track_id: zone_polygon} for each candidate (last zone wins)
    """
    selected_tids: set   = set()
    track_zone_map: dict = {}

    for zone_poly in zone_polygons:
        inner_poly = shrink_polygon(zone_poly, PPE_ZONE_INNER_RATIO)
        pts = to_pixel_polygon(inner_poly, frame_h, frame_w)
        for person in tracked_persons:
            bbox = person.get("bbox", [])
            if len(bbox) != 4:
                continue
            x1, y1, x2, y2 = bbox
            px, py = (x1 + x2) / 2, (y1 + y2) / 2
            if point_in_zone(px, py, pts):
                tid = person["track_id"]
                selected_tids.add(tid)
                track_zone_map[tid] = zone_poly

    candidates = [p for p in tracked_persons if p.get("track_id") in selected_tids]
    return candidates, track_zone_map


def _select_one_per_zone_with_pose(
    candidates: list,
    raised_flags: list,
    zone_polygons: list,
    frame_w: int,
    frame_h: int,
) -> tuple[list, dict]:
    """
    For each zone polygon, select exactly one person:
      - Priority 1: raised-hand person closest to the zone centre.
      - Priority 2 (fallback): closest person regardless of pose.

    Returns:
        selected      : deduplicated list of selected persons (at most 1 per zone)
        track_zone_map: {track_id: zone_polygon} for each selected person
    """
    if not candidates:
        return [], {}

    raised_tids = {
        p["track_id"] for p, raised in zip(candidates, raised_flags) if raised
    }

    selected_tids: set   = set()
    track_zone_map: dict = {}

    for zone_poly in zone_polygons:
        pts = np.array(
            [[int(x * frame_w), int(y * frame_h)] for x, y in zone_poly],
            dtype=np.float32,
        )
        zx = sum(x for x, y in zone_poly) / len(zone_poly) * frame_w
        zy = sum(y for x, y in zone_poly) / len(zone_poly) * frame_h

        in_zone: list[tuple] = []
        for person in candidates:
            bbox = person.get("bbox", [])
            if len(bbox) != 4:
                continue
            x1, y1, x2, y2 = bbox
            px, py = (x1 + x2) / 2, (y1 + y2) / 2
            if cv2.pointPolygonTest(pts, (px, py), measureDist=False) < 0:
                continue
            dist = (px - zx) ** 2 + (py - zy) ** 2
            in_zone.append((person, dist))

        if not in_zone:
            continue

        raised_in_zone = [(p, d) for p, d in in_zone if p["track_id"] in raised_tids]
        pool = raised_in_zone if raised_in_zone else in_zone

        best_person = min(pool, key=lambda x: x[1])[0]
        tid = best_person["track_id"]
        selected_tids.add(tid)
        track_zone_map[tid] = zone_poly

    selected = [p for p in candidates if p.get("track_id") in selected_tids]
    return selected, track_zone_map
