import platform
import shutil
from pathlib import Path
import re
import unicodedata


def get_poppler_path():
    system = platform.system()

    # Windows -> require manual folder (Debug)
    if system == "Windows":
        return r"D:/Packages/Poppler/Release-24.08.0-0/poppler-24.08.0/Library/bin"

    # Linux (Docker) -> poppler-utils is installed, so return None
    if system == "Linux":
        if shutil.which("pdftoppm"):
            return None  # pdf2image will auto-locate the binary
        else:
            raise RuntimeError("Poppler is not installed in container.")

    # macOS
    if system == "Darwin":
        return "/opt/homebrew/bin"

    return None

def find_parent(name: str):
    p = Path(__file__).resolve()
    for parent in p.parents:
        if parent.name.lower() == name.lower():
            return parent
    raise RuntimeError(f"Không tìm thấy thư mục {name}")

def validate_source(source: str, available_sources: set[str]) -> str | None:
    if not source:
        return None

    source = source.strip()

    for s in available_sources:
        if s.lower() == source.lower():
            return s   # trả về tên file đúng chuẩn trong DB
    return None


def is_heading_md(line: str) -> bool:
    return bool(re.match(r'^#{1,6}\s+', line.strip()))

def is_heading(line: str) -> bool:
    """Nhận diện heading"""
    return bool(
        re.match(r'^(#+\s+|\d+\.|\d+\)|[A-Z][^a-z]{3,})', line.strip())
    )

def normalize_text(s: str) -> str:
    return unicodedata.normalize("NFC", s)
