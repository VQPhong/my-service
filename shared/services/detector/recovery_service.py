"""
Recovery service: tái xử lý summary cho các session có status 'running'
mà còn dữ liệu trên disk (track_summary.json + person_*.jpg trong boxed/).

Luồng per session:
  1. Kiểm tra session_dir và track_summary.json tồn tại
  2. Đọc track_summary.json -> tính toán stats
  3. Scan boxed/person_*.jpg -> rebuild image_rows
  4. delete_session_summaries() (idempotency)
  5. update_run_log(status='completed')
  6. insert_violation_summary()
  7. summarize_run_log(image_rows) -> status = 'summarized'
"""

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from shared.core.paths import DATA_ROOT
from shared.core.setting import MIN_SAMPLE_FRAMES
from shared.repository.ssms.ppe_log_repo import ppe_log_repository


def _resolve_session_dir(session_dir_str: str) -> Optional[Path]:
    """
    Resolve session_dir từ DB (có thể là host path) về local path.
    Thử đường dẫn gốc trước, nếu không tồn tại thử DATA_ROOT / session_name.
    """
    p = Path(session_dir_str)
    if p.exists():
        return p
    local = DATA_ROOT / p.name
    if local.exists():
        return local
    return None


def recover_one_session(run_log: dict) -> str:
    """
    Tái xử lý summary cho một session 'running'.

    Args:
        run_log: dict với keys: id, session_id, session_dir, camera_id, start_time

    Returns:
        'recovered' | 'failed'
    """
    run_log_id  = run_log["id"]
    session_id  = run_log["session_id"]
    camera_id   = run_log.get("camera_id") or session_id
    start_time  = run_log.get("start_time")
    if isinstance(start_time, str):
        try:
            start_time = datetime.fromisoformat(start_time)
        except ValueError:
            start_time = datetime.now()

    # 1. Resolve session directory
    session_dir = _resolve_session_dir(run_log.get("session_dir", ""))
    if session_dir is None:
        print(f"[RecoveryService:{session_id}] session_dir not found -> marking failed")
        ppe_log_repository.mark_failed(run_log_id)
        return "failed"

    # 2. Check track_summary.json
    track_summary_path = session_dir / "track_summary.json"
    if not track_summary_path.exists():
        print(f"[RecoveryService:{session_id}] track_summary.json not found -> marking failed")
        ppe_log_repository.mark_failed(run_log_id)
        return "failed"

    with open(track_summary_path, "r", encoding="utf-8") as f:
        track_summary = json.load(f)

    # 3. Compute per-session stats from track_summary
    total_persons = sum(
        1 for t in track_summary if t.get("frame_count", 0) >= MIN_SAMPLE_FRAMES
    )
    violating_persons = sum(
        1 for t in track_summary
        if t.get("frame_count", 0) >= MIN_SAMPLE_FRAMES and t.get("is_violation", False)
    )
    all_violations: set = set()
    for t in track_summary:
        all_violations.update(t.get("main_violations", []))
    main_viol_str = ",".join(sorted(all_violations)) if all_violations else None

    # Map track_id -> violation string for image_rows
    violation_str_map: dict[int, Optional[str]] = {
        t["track_id"]: (",".join(t["main_violations"]) if t.get("main_violations") else None)
        for t in track_summary
        if "track_id" in t
    }

    # 4. Scan boxed/person_*.jpg -> rebuild image_rows
    boxed_dir = session_dir / "boxed"
    image_rows = []
    file_pattern = re.compile(r"^person_(\d+)_(ok|ng)_(boxed|raw)\.jpg$")

    if boxed_dir.exists():
        for fname in sorted(boxed_dir.glob("person_*.jpg")):
            m = file_pattern.match(fname.name)
            if not m:
                continue
            tid      = int(m.group(1))
            img_type = m.group(2)   # "ok" or "ng"
            src_type = m.group(3)   # "boxed" or "raw"

            image_type_str = img_type if src_type == "boxed" else f"{img_type}_raw"
            viol_str       = violation_str_map.get(tid)

            image_rows.append((
                run_log_id,
                None,               # DetectionLogId
                image_type_str,
                fname.name,
                str(fname),         # FilePath
                viol_str,
                str(boxed_dir),     # FolderPath
            ))

    # 5. Delete existing summaries (idempotency for repeated recovery calls)
    ppe_log_repository.delete_session_summaries(run_log_id)

    # 6. Update RunLog -> 'completed'
    end_time = datetime.now()
    ppe_log_repository.update_run_log(
        run_log_id=run_log_id,
        end_time=end_time,
        status="completed",
        total_frames=0,
        total_violations=violating_persons,
        video_path=None,
    )

    # 7. Insert ViolationSummary
    ppe_log_repository.insert_violation_summary(
        run_log_id=run_log_id,
        area_name=camera_id,
        monitor_date=start_time.date(),
        time_from=start_time.time(),
        time_to=end_time.time(),
        total_detections=total_persons,
        violation_count=violating_persons,
        violation_datetime=None,
        main_violation_behavior=main_viol_str,
    )

    # 8. Summarize to DB -> status = 'summarized'
    ppe_log_repository.summarize_run_log(run_log_id, image_rows)

    print(
        f"[RecoveryService:{session_id}] recovered - "
        f"{total_persons} persons, {violating_persons} violations, "
        f"{len(image_rows)} image rows"
    )
    return "recovered"


def recover_sessions(session_id: Optional[str] = None) -> list[dict]:
    """
    Recover tất cả session có status 'running', hoặc chỉ một session cụ thể.

    Args:
        session_id: nếu cung cấp, chỉ xử lý session đó.

    Returns:
        List of {session_id, status: 'recovered'|'failed'|'error', detail?}
    """
    running = ppe_log_repository.get_running_sessions(session_id)

    if not running:
        return []

    results = []
    for run_log in running:
        sid = run_log["session_id"]
        try:
            status = recover_one_session(run_log)
            results.append({"session_id": sid, "status": status})
        except Exception as e:
            print(f"[RecoveryService:{sid}] unexpected error: {e}")
            results.append({"session_id": sid, "status": "error", "detail": str(e)})

    return results
