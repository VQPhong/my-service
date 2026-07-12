# TODO: Nâng cấp kiến trúc PPE Camera cho Edge Device

## Bối cảnh

Hiện tại toàn bộ pipeline chạy trong **1 process duy nhất**:

```
Camera -> Inference (YOLO/PyTorch) -> Tracking -> Evaluate -> Save JPEG -> DB -> Encode MP4
```

Vấn đề khi deploy lên thiết bị biên:
- PyTorch + Ultralytics chiếm ~1–2 GB RAM khi khởi động
- Model FP32 đầy đủ, không tối ưu cho CPU edge
- Encode MP4 + ghi DB chạy tại chỗ - nặng không cần thiết
- Không tận dụng được hardware accelerator (NPU / TensorRT / OpenVINO)

---

## Kiến trúc mục tiêu

```
┌──────────────────────────────────┐      ┌──────────────────────────────────┐
│         EDGE DEVICE              │      │         CENTRAL SERVER           │
│                                  │      │                                  │
│  CameraManager                   │ HTTP │  EventReceiver (FastAPI)         │
│      ↓                           │─────►│      ↓                           │
│  InferenceAgent (ONNX/TRT)       │      │  FrameSaver (DB + MP4)           │
│      ↓                           │      │  ViolationSummary                │
│  ViolationEvaluator              │      │  Dashboard / API                 │
│      ↓                           │      │                                  │
│  EventPublisher                  │      │                                  │
│  (chỉ gửi kết quả + frame NG)    │      │                                  │
└──────────────────────────────────┘      └──────────────────────────────────┘
```

---

## Danh sách việc cần làm

### Ưu tiên 1 - Tối ưu model inference (ít rủi ro, lợi ích lớn nhất)

- [ ] Export các model `.pt` sang định dạng `.onnx`
  - `yolov8n`, `head-hand3`, `mask-v2`
  - Script export: `model.export(format="onnx", imgsz=640, opset=17)`
- [ ] Thay `YOLO(path)` trong `yolo_models_utils.py` bằng `onnxruntime.InferenceSession`
  - Bỏ dependency PyTorch khỏi runtime image
  - Giữ nguyên interface `get_model(key)` - chỉ thay phần load bên trong
- [ ] Thêm support chọn backend qua env var `INFERENCE_BACKEND=onnx|pytorch|tensorrt`
- [ ] Giảm input resolution từ 640×640 xuống 320×320 và đo lại accuracy
- [ ] Bật execution provider phù hợp theo thiết bị:
  - x86 Mini PC: `CPUExecutionProvider`
  - Intel NUC: `OpenVINOExecutionProvider`
  - NVIDIA Jetson: `TensorrtExecutionProvider`

### Ưu tiên 2 - Tách FrameSaver + DB ra khỏi Edge

- [ ] Tạo `EdgeEventPublisher` trong `shared/services/` - thay thế gọi trực tiếp `FrameSaver`
  - Gửi HTTP POST `(session_id, track_summary, violation_frames_jpeg)` về Central Server
  - Chỉ gửi frame có vi phạm (`is_violation=True`), không gửi toàn bộ raw frames
- [ ] Tạo endpoint nhận event trên Central Server
  - Nhận payload từ edge, ghi DB, lưu ảnh, trigger encode MP4
- [ ] Bỏ `COPY assets` và DB dependency khỏi Edge image
  - Edge image không cần `msodbcsql17`, không cần `unixodbc`
- [ ] Thêm retry/queue cục bộ tại edge khi mất kết nối tới server
  - Lưu tạm event vào local SQLite, gửi lại khi có mạng

### Ưu tiên 3 - Giảm tải runtime

- [ ] Giảm `BATCH_SIZE` từ 8 xuống 2–4 cho thiết bị RAM thấp
- [ ] Thêm `FRAME_STRIDE` (env var) - xử lý 1 trong N frames, bỏ qua phần còn lại
  - Ví dụ: `FRAME_STRIDE=2` -> xử lý 15 FPS thay vì 30 FPS
- [ ] Chỉ lưu JPEG khi có người trong zone (bỏ lưu frame trống)
- [ ] Đánh giá thay OCSort bằng **ByteTracker** (nhẹ hơn, ít tham số hơn)
- [ ] Bỏ encode MP4 tại edge hoàn toàn (`SAVE_VIDEO=False` mặc định trên edge)

---

## Tham khảo theo loại thiết bị

| Thiết bị | Backend | RAM tối thiểu | Ghi chú |
|----------|---------|---------------|---------|
| x86 Mini PC (hiện tại) | ONNXRuntime CPU | 8 GB | Ít thay đổi nhất |
| Intel NUC | OpenVINO | 4 GB | Dùng iGPU Intel |
| NVIDIA Jetson Orin/Nano | TensorRT FP16 | 4 GB | GPU on-chip, tốt nhất |
| Raspberry Pi 4/5 | TFLite / ONNX ARM | 4 GB | Chỉ camera đơn, FPS thấp |
| Hailo-8 accelerator | Hailo SDK | 2 GB | NPU chuyên dụng |

---

## Files liên quan

| File | Thay đổi dự kiến |
|------|-----------------|
| `shared/utils/detector/yolo_models_utils.py` | Thêm ONNX backend, chọn theo env var |
| `shared/services/detector/detector_service.py` | Tách inference logic, hỗ trợ multi-backend |
| `shared/utils/camera/frame_saver_utils.py` | Tách thành EdgeSaver (nhẹ) + CentralSaver (đầy đủ) |
| `shared/manager/detection/detection_manager.py` | Thêm FRAME_STRIDE, giảm BATCH_SIZE |
| `app_modules/ppe_camera/Dockerfile` | Bỏ DB driver nếu dùng edge-only image |
| `app_modules/ppe_camera/docker-compose.yaml` | Thêm env: `INFERENCE_BACKEND`, `FRAME_STRIDE` |
