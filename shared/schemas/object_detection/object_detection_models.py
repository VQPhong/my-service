from pydantic import BaseModel
from typing import List


class DetectedObject(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    bbox: List[int]  # [x1, y1, x2, y2]


class DetectResponse(BaseModel):
    model_key: str
    count: int
    objects: List[DetectedObject]
