from typing import List
from pydantic import BaseModel, Field


class Point(BaseModel):
    x: float
    y: float


class BoundingBox(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int


class ComponentCandidate(BaseModel):
    id: int
    bbox: BoundingBox
    area: int
    centroid: Point


class ComponentExtractionResult(BaseModel):
    image_width: int
    image_height: int
    num_components: int
    components: List[ComponentCandidate]


class TileMeta(BaseModel):
    tile_id: int
    image: str
    origin: List[int]
    size: List[int]


class TileDetection(BaseModel):
    tile_image: str
    bbox: List[int]
    conf: float


class FinalDetection(BaseModel):
    id: int
    bbox: List[int]
    confidence: float
    iou_with_candidate: float


class BoundingBoxV2(BaseModel):
    x: int = Field(..., description="Top-left x")
    y: int = Field(..., description="Top-left y")
    w: int = Field(..., gt=0, description="Width")
    h: int = Field(..., gt=0, description="Height")

    @property
    def x1(self):
        return self.x

    @property
    def y1(self):
        return self.y

    @property
    def x2(self):
        return self.x + self.w

    @property
    def y2(self):
        return self.y + self.h

    @property
    def area(self):
        return self.w * self.h
