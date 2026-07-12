from typing import Optional

from fastapi import APIRouter, HTTPException

from shared.services.detector.recovery_service import recover_sessions

router = APIRouter(prefix="/ppe", tags=["PPE Session Recovery"])


@router.post("/session/recover")
def recover(session_id: Optional[str] = None):
    """
    Tái xử lý summary cho các session có status 'running'.

    - Không truyền session_id: recover tất cả session 'running' còn dữ liệu trên disk.
    - Truyền session_id: chỉ recover session đó.

    Mỗi session sẽ có status:
    - 'recovered': đã cập nhật DB thành công -> status = 'summarized'.
    - 'failed': không còn dữ liệu trên disk -> status = 'failed'.
    - 'error': lỗi không mong đợi trong quá trình recover.
    """
    try:
        results = recover_sessions(session_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "recovered": sum(1 for r in results if r["status"] == "recovered"),
        "failed":    sum(1 for r in results if r["status"] == "failed"),
        "errors":    sum(1 for r in results if r["status"] == "error"),
        "sessions":  results,
    }
