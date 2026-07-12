from pydantic import BaseModel
from typing import List, Union


class Prediction(BaseModel):
    class_name: str
    class_id: int
    confidence: float


class ModelResult(BaseModel):
    model_id: str
    predictions: List[Prediction]


# --- Define ensemble result of detection with bbox position --- #
class EnsembleResult(BaseModel):
    name_voted: Union[str, List[str]]
    is_tied: bool
    classification_results: List[ModelResult]
    x1: float
    x2: float
    y1: float
    y2: float


# --- Define result of detection with bbox position --- #
class DetectionDto(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: str