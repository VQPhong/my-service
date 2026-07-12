from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/control")


def bind_scheduler(schedulers: dict):
    """
    Bind các endpoint điều khiển scheduler.

    schedulers: dict ánh xạ camera_id -> CameraScheduler.
    Các endpoint /start-camera và /stop-camera sẽ áp dụng cho TẤT CẢ cameras.
    """

    @router.post("/start-camera")
    async def start_camera():
        try:
            for s in schedulers.values():
                s.trigger()
            return {"status": "camera enabled"}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @router.post("/stop-camera")
    async def stop_camera():
        try:
            for s in schedulers.values():
                s.clear_trigger()
            return {"status": "camera disabled"}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    return router
