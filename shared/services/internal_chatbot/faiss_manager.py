from pathlib import Path
import shutil


def clone_index(main_path, temp_path):
    main_path = Path(main_path)
    temp_path = Path(temp_path)

    if temp_path.exists():
        shutil.rmtree(temp_path)

    if main_path.exists():
        shutil.copytree(main_path, temp_path)
        print("📦 Cloned index → temp")
    else:
        print("📦 No existing index → create new temp")


def safe_swap_index(main_path, temp_path):
    main_path = Path(main_path)
    temp_path = Path(temp_path)
    backup_path = main_path.parent / (main_path.name + "_backup")  # ✅ FIX

    try:
        if backup_path.exists():
            shutil.rmtree(backup_path)

        if main_path.exists():
            main_path.rename(backup_path)

        temp_path.rename(main_path)

        if backup_path.exists():
            shutil.rmtree(backup_path)

        print("🔄 Swap index thành công")

    except Exception as e:
        print("❌ Swap lỗi, rollback:", e)

        if backup_path.exists():
            backup_path.rename(main_path)

        if temp_path.exists():
            shutil.rmtree(temp_path)


def cleanup_temp(temp_path):
    temp_path = Path(temp_path)

    if temp_path.exists():
        shutil.rmtree(temp_path)