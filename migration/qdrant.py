"""Qdrant migration runner.

Usage:
    python migration/qdrant.py [migration_file]

If no migration_file is given, lists available migrations and prompts to select.

Connection params are read from env vars or prompted interactively:
    QDRANT_URL      (default: http://localhost:6333)
    QDRANT_API_KEY  (optional)
    QDRANT_VECTOR_SIZE (default: 2560)
    QDRANT_EMBED_MODEL (default: qwen3-embedding:4b)
    QDRANT_OLLAMA_URL  (default: http://localhost:11434)
"""
import importlib.util
import os
import sys
from pathlib import Path

MIGRATIONS_DIR = Path(__file__).parent / "qdrant"
_OK_SUFFIX     = "_ok"


def _load_connection_params() -> dict:
    url        = os.getenv("QDRANT_URL")
    api_key    = os.getenv("QDRANT_API_KEY")
    vec_size   = os.getenv("QDRANT_VECTOR_SIZE")
    embed_model = os.getenv("QDRANT_EMBED_MODEL")
    ollama_url  = os.getenv("QDRANT_OLLAMA_URL")

    print("\n=== Qdrant Migration Runner ===")
    print("Để dùng giá trị mặc định, nhấn Enter.\n")

    if not url:
        url = input("QDRANT_URL [http://172.xxx.51.5:8001]: ").strip() or "http://172.xxx.51.5:8001"
    if not api_key:
        api_key = input("QDRANT_API_KEY [để trống nếu không có]: ").strip() or None
    if not vec_size:
        vec_size = input("QDRANT_VECTOR_SIZE [2560]: ").strip() or "2560"
    if not embed_model:
        embed_model = input("QDRANT_EMBED_MODEL [qwen3-embedding:4b]: ").strip() or "qwen3-embedding:4b"
    if not ollama_url:
        ollama_url = input("QDRANT_OLLAMA_URL [http://172.xxx.51.5:11434]: ").strip() or "http://172.xxx.51.5:11434"

    return {
        "url":          url,
        "api_key":      api_key,
        "vector_size":  int(vec_size),
        "embed_model":  embed_model,
        "ollama_url":   ollama_url,
    }


def _list_migrations() -> list[Path]:
    files = sorted(MIGRATIONS_DIR.glob("*.py"))
    return [f for f in files if not f.name.startswith("_")]


def _pick_migration(files: list[Path]) -> Path:
    print("\nCác migration file có sẵn:")
    for i, f in enumerate(files, 1):
        suffix = "  [đã chạy]" if f.stem.endswith(_OK_SUFFIX) else ""
        print(f"  {i}. {f.name}{suffix}")
    raw = input("\nChọn số thứ tự: ").strip()
    try:
        idx = int(raw) - 1
        return files[idx]
    except (ValueError, IndexError):
        print("Lựa chọn không hợp lệ.")
        sys.exit(1)


def _run_migration(filepath: Path, params: dict) -> None:
    stem = filepath.stem

    if stem.endswith(_OK_SUFFIX):
        confirm = input(f"\n⚠️  File '{filepath.name}' đã được đánh dấu _ok (đã chạy trước đó).\n"
                        "Bạn có thực sự muốn chạy lại không? (y/n): ").strip().lower()
        if confirm != "y":
            print("Hủy.")
            return

    print(f"\nĐang chạy: {filepath.name}")

    spec   = importlib.util.spec_from_file_location("_migration", filepath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not hasattr(module, "run"):
        print("Lỗi: migration file phải có hàm run(params: dict) -> None")
        sys.exit(1)

    module.run(params)

    # Rename file to add _ok suffix (only if not already present)
    if not stem.endswith(_OK_SUFFIX):
        new_name = filepath.with_name(stem + _OK_SUFFIX + ".py")
        filepath.rename(new_name)
        print(f"✓ Đổi tên thành: {new_name.name}")
    else:
        print("✓ Hoàn thành (file đã có hậu tố _ok, không đổi tên lại).")


def main() -> None:
    params = _load_connection_params()

    files = _list_migrations()
    if not files:
        print(f"\nKhông có migration file nào trong {MIGRATIONS_DIR}")
        sys.exit(0)

    if len(sys.argv) > 1:
        target = Path(sys.argv[1])
        if not target.is_absolute():
            target = MIGRATIONS_DIR / target
        if not target.exists():
            print(f"File không tồn tại: {target}")
            sys.exit(1)
        filepath = target
    else:
        filepath = _pick_migration(files)

    _run_migration(filepath, params)


if __name__ == "__main__":
    main()
