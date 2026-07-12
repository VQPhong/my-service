from typing import List, Optional
from pydantic import BaseModel


class BomItem(BaseModel):
    text: str
    type: str           # tên pattern, vd: "part_number_hyphen"
    category: str       # connector | cable | part | accessory
    bbox: List[List[int]]  # 4 điểm: [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
    confidence: float
    color_bgr: List[int]   # màu BGR dùng để vẽ bbox trên ảnh annotated
    page: Optional[int] = None  # None = ảnh đơn; 1-based = trang PDF


class BomScanPaths(BaseModel):
    original: str
    raw_text: str
    classified: str
    annotated_pages: List[str]  # 1 phần tử với ảnh đơn, nhiều phần tử với PDF


class BomUploadResponse(BaseModel):
    id: int
    status: str          # "processing"
    message: str


class BomScanResponse(BaseModel):
    id: int
    status: str
    total_pages: int         # 1 với ảnh đơn, N với PDF
    total_detected: int      # tổng số text OCR phát hiện được
    total_classified: int    # số BOM items phân loại được (bỏ ignore)
    items: List[BomItem]
    paths: BomScanPaths
