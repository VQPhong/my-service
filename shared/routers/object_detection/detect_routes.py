from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from shared.schemas.object_detection.object_detection_models import DetectResponse
from shared.services.object_detection.object_detection_service import run_detection

router = APIRouter(prefix="/object-detection", tags=["Object Detection"])


@router.post("/detect", response_model=DetectResponse)
async def detect(
    image: UploadFile = File(..., description="Image file (jpg, png, bmp, ...)"),
    model_key: str = Form(..., description="Model key defined in config.json"),
    conf: float = Form(0.25, description="Confidence threshold"),
    iou: float = Form(0.45, description="IoU threshold for NMS"),
) -> DetectResponse:
    """Detect objects in an uploaded image using the specified model key."""
    try:
        image_bytes = await image.read()
        return run_detection(image_bytes, model_key, conf, iou)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
