from datetime import time as dtime, timedelta


def decrypt_fpath(encrypted: str) -> str:
    """
    Giải mã giá trị Fpath từ bảng CV_Camera.
    Hiện tại là placeholder - trả về chuỗi gốc.
    Cần thay bằng logic giải mã 2 chiều thực tế.
    """
    return encrypted


def td_to_time(value) -> dtime:
    if isinstance(value, dtime):
        return value
    if isinstance(value, timedelta):
        total = int(value.total_seconds())
        h = total // 3600
        m = (total % 3600) // 60
        s = total % 60
        return dtime(h, m, s)
    raise TypeError(f"Unexpected type for TIME column: {type(value)}")