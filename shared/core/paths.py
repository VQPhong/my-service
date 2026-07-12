import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT      = Path(os.getenv("DATA_ROOT",      str(PROJECT_ROOT / "camera_stream_runtime")))
DATA_ROOT_HOST = Path(os.getenv("DATA_ROOT_HOST", str(DATA_ROOT)))

TEST_ROOT = PROJECT_ROOT / "test_output"

def ensure_dirs():
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    TEST_ROOT.mkdir(parents=True, exist_ok=True)


def to_host_path(path: str) -> str:
    """
    Convert a local DATA_ROOT path to the network-accessible DATA_ROOT_HOST path.

    Dùng để tạo đường dẫn UNC/share có thể đọc từ máy remote khác trong cùng mạng.
    Cấu hình: đặt biến môi trường DATA_ROOT_HOST thành UNC path, ví dụ:
        DATA_ROOT_HOST=\\\\192.xxx.1.10\\my-data\\camera_stream_runtime
    """
    if not path:
        return path
    path_str      = str(path)
    root_str      = str(DATA_ROOT)
    host_root_str = str(DATA_ROOT_HOST)
    if path_str.startswith(root_str):
        rel = path_str[len(root_str):]
        if "\\" in host_root_str:
            rel = rel.replace("/", "\\")
        return host_root_str + rel
    return path_str
