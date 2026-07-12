import os
import json
import time
import threading
import shared.core.setting

from ultralytics import YOLO
from typing import List

from shared.core.setting import MODEL_TTL
from shared.core.setting import CONF_THRESHOLD
from shared.schemas.pcb_extractor.pcb_extractor_models import TileDetection

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_ASSETS_PATH = os.path.normpath(os.path.join(_BASE_DIR, "../../../assets"))
ASSETS_PATH = os.getenv("ASSETS_PATH", _DEFAULT_ASSETS_PATH)
CONFIG_PATH = os.path.normpath(os.path.join(ASSETS_PATH, "yolo-models/config.json"))
print(f"[Model Management] ASSETS_PATH: {ASSETS_PATH}")
print(f"[Model Management] CONFIG_PATH: {CONFIG_PATH}")

# Cache with format { key: {"model": YOLO, "last_used": timestamp} }
MODEL_CACHE = {}
CACHE_LOCK = threading.Lock()

SMB_PREFIX = os.getenv("SMB_PREFIX", "//192.xxx.0.3/Share")
CONTAINER_PREFIX = os.getenv("CONTAINER_PREFIX", "/mnt/models")

def _load_config():
    """
    Load JSON config and return as a dictionary.
    """
    try:
        if not os.path.exists(CONFIG_PATH):
            print(f"[Model Management] Config file not found at: {CONFIG_PATH}")
            return {}
        with open(CONFIG_PATH, "r") as f:
            data = json.load(f)
        return data
    except Exception as e:
        print(f"Error loading config.json: {e}")
        return {}

def translate_model_path(path: str) -> str:
    """
    Convert SMB path to container-mounted path.
    """
    if path.startswith(SMB_PREFIX):
        relative = path[len(SMB_PREFIX):].lstrip("/\\")
        return os.path.normpath(os.path.join(CONTAINER_PREFIX, relative))
    return os.path.normpath(path)

def get_model_path(key: str):
    """
    Get model path for given key from config.json (first match).
    Will be replaced by getting data from database.
    """

    # TODO: Đưa vào trong database hoặc API để 'động' hơn
    cfg = _load_config()
    if key not in cfg:
        print(f"[Model Management] Key '{key}' not found in config.json")
        return None

    raw_path = cfg[key]
    # Resolve relative paths against ASSETS_PATH
    if not os.path.isabs(raw_path):
        resolved_path = os.path.normpath(os.path.join(ASSETS_PATH, raw_path))
    else:
        resolved_path = translate_model_path(raw_path)

    if not os.path.exists(resolved_path):
        print(f"[Model Management] Model file not found: {resolved_path}")
        return None

    return resolved_path


def get_model(key: str):
    """
    Get YOLO model, lazy load, and refresh Time To Live (TTL).
    """
    try:
        path = get_model_path(key)
        if path is None:
            return None

        with CACHE_LOCK:
            # Refresh existing (Having key in MODEL_CACHE)
            if key in MODEL_CACHE:
                MODEL_CACHE[key]["last_used"] = time.time()
                return MODEL_CACHE[key]["model"]

            # Load new model (Not having key in MODEL_CACHE)
            if not os.path.exists(path):
                print(f"[Model Management] Model path not found during cache load: {path}")
                return None

            print(f"[Model Management] Loading '{key}' from {path} ...")
            t0 = time.time()
            model = YOLO(path)
            elapsed = time.time() - t0
            MODEL_CACHE[key] = {
                "model": model,
                "last_used": time.time()
            }
            print(f"[Model Management] '{key}' loaded in {elapsed:.1f}s.")
            return model
    except Exception as e:
        print(f"[Model Management] Unexpected error loading YOLO model '{key}': {e}")
        return None


def detect_object_no_parsing(frame, conf=0.25, iou=0.45, key=None, base_model=None):
    try:
        if not base_model:
            model = get_model(key)
        else:
            model = base_model

        if not model:
            return []

        results = model(source=frame, conf=conf, iou=iou, verbose=False)[0]
        return results
    except Exception as e:
        print(f"[Detector] Error in detect_object_no_parsing: {e}")
        return []


def cleanup_models():
    """
    Unload models not used within TTL.
    """
    while True:
        with CACHE_LOCK:
            now = time.time()
            to_delete = [
                key for key, val in MODEL_CACHE.items()
                if now - val["last_used"] > MODEL_TTL
            ]
            for key in to_delete:
                print(f"You are terminated, {key}.")
                del MODEL_CACHE[key]
        time.sleep(shared.core.setting.TIME_RECHECK)

# Start cleanup thread
threading.Thread(target=cleanup_models, daemon=True).start()


def detect_on_tiles(
    tile_dir: str,
    model_path: str
) -> List[TileDetection]:

    model = YOLO(model_path)
    results_all: List[TileDetection] = []

    for fname in os.listdir(tile_dir):
        if not fname.endswith(".png"):
            continue

        path = os.path.join(tile_dir, fname)
        results = model(path, conf=CONF_THRESHOLD, verbose=False)

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                results_all.append(
                    TileDetection(
                        tile_image=fname,
                        bbox=[x1, y1, x2, y2],
                        conf=float(box.conf[0]),
                    )
                )

    return results_all
