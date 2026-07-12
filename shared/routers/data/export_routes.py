import shutil
from pathlib import Path
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from shared.core.paths import DATA_ROOT

router = APIRouter(prefix="/data", tags=["Data Export"])

@router.get("/export/all")
def export_all_sessions():
    if not DATA_ROOT.exists():
        raise HTTPException(status_code=404, detail="No data directory found")

    session_dirs = [
        d for d in DATA_ROOT.iterdir()
        if d.is_dir() and d.name.startswith("session_")
    ]

    if not session_dirs:
        raise HTTPException(status_code=404, detail="No sessions to export")

    try:
        zip_path = DATA_ROOT / "all_sessions.zip"

        # Remove old zip if exists
        if zip_path.exists():
            zip_path.unlink()

        # Create zip with all session folders
        shutil.make_archive(
            base_name=str(zip_path.with_suffix("")),
            format="zip",
            root_dir=DATA_ROOT
        )

        return FileResponse(
            path=zip_path,
            filename="all_sessions.zip",
            media_type="application/zip"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/session/{session_id}")
def delete_session(session_id: str):
    session_dir = DATA_ROOT / session_id

    if not session_dir.exists() or not session_dir.is_dir():
        raise HTTPException(status_code=404, detail="Session not found")

    try:
        shutil.rmtree(session_dir)

        # Also remove zip if exists
        zip_path = DATA_ROOT / f"{session_id}.zip"
        if zip_path.exists():
            zip_path.unlink()

        return {
            "status": "deleted",
            "session_id": session_id
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))