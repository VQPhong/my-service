import json
from pathlib import Path
from fastapi import APIRouter, HTTPException

from shared.services.detector.analyzer_services import analyze_frame
from shared.schemas.camera.analystic_schema import SessionViolationResponse

router = APIRouter(prefix="/ppe", tags=["PPE Violation"])

@router.post("/violation/analyze", response_model=SessionViolationResponse)
def analyze_session(session_path: str):
    json_path = Path(session_path) / "result_detected.json"

    if not json_path.exists():
        raise HTTPException(status_code=404, detail="result_detected.json not found")

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            frames = json.load(f)

        results = [analyze_frame(frame) for frame in frames]

        return SessionViolationResponse(
            session=Path(session_path).name,
            total_frames=len(results),
            results=results,
        )
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=422, detail=f"Invalid JSON in result file: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
