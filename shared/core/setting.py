import os
from datetime import time

# constants.py
APP_NAME = "my-servicey"
VERSION = "1.0.0"

DEFAULT_CONFIDENCE = 0.25
DEFAULT_IOU = 0.45

# YOLO_CONFIG_PATH = "assets/yolo-models/config.json"

MODEL_TTL = 10 * 60  # X minutes
TIME_RECHECK = 60   # 60 sec
JPEG_QUALITY = 70


# TODO: Đưa đống này vào db
CAMERA_LIST = [
    {
        "camera_id": "cam01",
        "video_path": os.getenv("CAM01_VIDEO_PATH"),
    },
    # {
    #     "camera_id": "cam02",
    #     "video_path": os.getenv("CAM02_VIDEO_PATH"),
    # },
]

CAMERA_REGIONS = {
    "cam01": [
        {
            "name": "zone_A",
            "bbox": [100, 50, 400, 300],
        },
        {
            "name": "zone_B",
            "bbox": [450, 100, 800, 500],
        }
    ],
    # "cam02": [
    #     {
    #         "name": "entrance",
    #         "bbox": [200, 200, 600, 600],
    #     }
    # ]
}

CAMERA_ALLOWED_RANGES = [
    (time(6, 0), time(6, 10)),
    (time(8, 55), time(9, 20)),
    (time(12, 0), time(12, 15)),
    (time(15, 15), time(15, 25)),
    (time(17, 30), time(17, 40)),
    (time(9, 35), time(9, 59)),
]

CAMERA_ALLOWED_RANGES_2 = [
    (time(6, 0), time(18, 10)),
]

# CAMERA_ALLOWED_RANGES = [
#     (time(15, 40), time(16, 15)),
#     (time(10, 27), time(10, 42)),
# ]


COLOR_MAP = {
    "ok": "#39B54A",  # Green
    "warning": "#FFD60A",  # Yellow
    "ng": "#FF0000", # Red

    "head_hat": "#39B54A",
    "head_bare": "#FF3B30",  # Red

    "face_mask": "#39B54A",
    "face_bare": "#FF3B30",  # Red

    "hand_gloves": "#0084FF",  # Blue
    "hand_bare": "#FF9500",  # Orange

    "no hat": "#FF3B30",
    "no gloves": "#FF9500",
    "no hat, no gloves": "#FF2D55",
}

# If False, a local video file plays once then ends the session (triggers summarize).
# If True, the video loops indefinitely (normal behaviour for live cameras / dev testing).
VIDEO_LOOP = True

# If True, export an annotated MP4 video at the end of each session.
# Set False to skip video encoding and save disk space / time.
SAVE_VIDEO = True

# If True, draw pose skeleton (keypoints + limbs) on frames when pose detection is active.
DRAW_SKELETON = True

# Number of frames collected before a single model.predict() call (batch inference).
# Increase for higher GPU utilisation; decrease if memory is tight.
BATCH_SIZE = 8

TILE_SIZE = 960
TILE_OVERLAP = 0.25  # 25% overlap
CONF_THRESHOLD = 0.05
IOU_THRESHOLD = 0.3

# TODO: Đưa vào config hoặc database
MODEL_PATH: str = os.getenv("MODEL_PATH")



# =======================
# Zone Monitor
# =======================
# TODO: Chuyển sang lấy động
ZONE_MONITOR_SLEEP_SECONDS: int = 25     # thời gian nghỉ giữa các lần check
# TODO: Chuyển sang lấy động
ZONE_MONITOR_CHECK_SECONDS: int = 5      # độ dài check window (capture + detect)
# TODO: Chuyển sang lấy động
ZONE_MONITOR_ABSENT_RATIO: float = 0.6  # tỉ lệ frame vắng mặt để kết luận zone absent
# TODO: Chuyển sang lấy động
ZONE_MONITOR_OVERLAP_THRESHOLD: float = 0.3  # ngưỡng overlap (person/zone) để coi là có mặt
# TODO: Chuyển sang lấy động
ZONE_MONITOR_PERSON_MODEL: str = "yolov8n"   # key model trong config.json dùng để detect người
# TODO: Chuyển sang lấy động
ZONE_MONITOR_DEBUG_FRAME_INTERVAL: int = 5   # lưu 1 ảnh debug mỗi N frame trong check window
# TODO: Chuyển sang lấy động
ZONE_MONITOR_DEBUG_VIDEO_FPS: int = 5        # FPS playback cho video debug


# -- Debug --------------------------------------------------------------------
# Đặt biến môi trường PROJ_DEBUG=1 để bật chế độ debug (lưu frame, video).
DEBUG: bool = os.getenv("PROJ_DEBUG", "1") == "1"

# =======================
# PPE Camera
# =======================
# TODO: Chuyển sang lấy động
# Ngưỡng tỉ lệ OK tối thiểu để xếp loại 1 người là OK (tính trên số frame detect được).
PPE_OK_RATIO_THRESHOLD: float = 0.4
MIN_SAMPLE_FRAMES = 1
# TODO: Chuyển sang lấy động
# Tỉ lệ co polygon zone về phía tâm để xác định vùng trong (inner zone).
# 0.7 = vùng trong chiếm 70%, rìa ngoài 30% sẽ không detect PPE.
PPE_ZONE_INNER_RATIO: float = 0.5

# -- Camera ID filter ----------------------------------------------------------
# Ưu tiên: env var CAMERA_ID -> giá trị này -> None (tất cả camera active từ DB).
PPE_CAMERA_ID = None  # str | None

# -- Motion Tracker ------------------------------------------------------------
# Khoảng cách pixel tối đa mà một người có thể di chuyển giữa 2 frame lưu liên
# tiếp (~1s). Nếu bbox center nhảy xa hơn ngưỡng này so với dự đoán velocity,
# track_id bị coi là bị OC-Sort ghép nhầm với người khác -> final_id mới được tạo.
MOTION_MAX_DISPLACEMENT_PX: int = 250
# Số frame vị trí giữ lại để tính velocity dự đoán.
MOTION_HISTORY_LEN: int = 5

# -- Streaming inference (capture và inference chạy song song) -----------------
# Dung lượng tối đa của inference_queue (backpressure capture -> inference).
PPE_INFER_QUEUE_SIZE: int = 16
# Flush batch_buffer sau N giây dù chưa đủ BATCH_SIZE (giảm alert latency).
PPE_INFER_FLUSH_SEC: float = 3.0

# -- PPE evaluation -----------------------------------------------------------
# Bỏ qua điều kiện giơ tay khi chọn người để đánh giá PPE.
# True  = chấp nhận tất cả người trong zone, không cần giơ tay.
# False = chỉ xét người được phát hiện đang giơ tay (mặc định).
PPE_SKIP_HAND_RAISE: bool = os.getenv("PPE_SKIP_HAND_RAISE", "0") == "1"

# -- Frame sampling ------------------------------------------------------------
# Khoảng thời gian tối thiểu (giây) giữa 2 frame được lưu và đưa vào inference.
# Video: tính theo vị trí video. RTSP: tính theo wall-clock.
# 0.25 = 4 frame/giây | 0.5 = 2 frame/giây | 1.0 = 1 frame/giây.
PPE_FRAME_INTERVAL_SEC: float = float(os.getenv("PPE_FRAME_INTERVAL_SEC", "0.25"))

# -- Alert (cảnh báo real-time khi phát hiện NG trong streaming inference) -----
PPE_ALERT_ENABLED: bool = os.getenv("PPE_ALERT_ENABLED", "1") != "0"
# Base URL của site nhận alert (ví dụ: http://192.xxx.1.20:5000). Để trống = tắt gọi API.
PPE_ALERT_API_BASE_URL: str = os.getenv("PPE_ALERT_API_BASE_URL")
# Xác thực SSL khi gọi API alert. Đặt False khi dùng self-signed cert (dev/LAN).
PPE_ALERT_SSL_VERIFY: bool = os.getenv("PPE_ALERT_SSL_VERIFY", "0") == "1"
# Số frame NG tối thiểu trước khi trigger alert.
PPE_ALERT_MIN_NG_SAMPLES: int = 2
# Tỉ lệ NG tối thiểu (0–1) để tính là vi phạm cần cảnh báo.
PPE_ALERT_NG_RATIO: float = 0.6
# Thời gian chờ tối thiểu (giây) giữa 2 lần alert cùng người cùng loại vi phạm.
PPE_ALERT_COOLDOWN_SEC: float = 60.0
# Số batch liên tiếp phải có NG ratio >= PPE_ALERT_NG_RATIO trước khi fire alert.
# Tránh false positive khi NG chỉ xuất hiện ở vài frame đầu rồi người đó OK trở lại.
PPE_ALERT_CONFIRM_BATCHES: int = 2

# -- DB Retry ------------------------------------------------------------------
# Số lần retry khi ghi DB thất bại do connection error.
DB_RETRY_COUNT: int = 3
# Thời gian chờ giữa các lần retry (giây).
DB_RETRY_DELAY_SEC: float = 2.0

# -- Super Debug ---------------------------------------------------------------
# Khi True: bỏ qua DB (CV_Camera, CV_CameraSchedule), chạy tuần tự
# tất cả video tại PPE_SUPER_DEBUG_PATH, mỗi video là một session riêng.
PPE_SUPER_DEBUG: bool = False
PPE_SUPER_DEBUG_PATH: str = os.getenv("PPE_SUPER_DEBUG_PATH", "")
# Zone mặc định cho super debug (normalized [0,1]): list of (x, y) tuples.
PPE_SUPER_DEBUG_ZONE: list = [
    (0.25, 0.0),
    (0.75, 0.0),
    (0.75, 0.95),
    (0.25, 0.95),
]

# =======================
# Qdrant
# =======================
QDRANT_URL         = os.getenv("QDRANT_URL")
QDRANT_API_KEY     = os.getenv("QDRANT_API_KEY")
QDRANT_COLLECTION        = os.getenv("QDRANT_COLLECTION", "qi_docs")
QDRANT_SKILLS_COLLECTION = os.getenv("QDRANT_SKILLS_COLLECTION", "qi_skills")
QDRANT_VECTOR_SIZE       = int(os.getenv("QDRANT_VECTOR_SIZE", "2560"))
QDRANT_EMBED_MODEL       = os.getenv("QDRANT_EMBED_MODEL", "qwen3-embedding:4b")
QDRANT_OLLAMA_URL  = os.getenv("QDRANT_OLLAMA_URL")

# =======================
# FalkorDB
# =======================
FALKOR_HOST       = os.getenv("FALKOR_HOST")
FALKOR_PORT       = int(os.getenv("FALKOR_PORT", "8004"))
FALKOR_PASSWORD   = os.getenv("FALKOR_PASSWORD")
FALKOR_GRAPH_NAME = os.getenv("FALKOR_GRAPH_NAME", "qi_graph")

# =======================
# PostgreSQL (Ingestor)
# =======================
POSTGRES_HOST     = os.getenv("POSTGRES_HOST")
POSTGRES_PORT     = int(os.getenv("POSTGRES_PORT", "8003"))
POSTGRES_USER     = os.getenv("POSTGRES_USER")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD")
POSTGRES_DB       = os.getenv("POSTGRES_DB", "rrc_machine_learning")
