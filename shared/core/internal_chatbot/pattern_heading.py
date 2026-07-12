# pattern_catalog.py
#todo: chuyen vao database

import re
from dataclasses import dataclass



@dataclass
class PatternDef:
    id: str
    label: str          # hiển thị trên UI

    example: str        # ví dụ minh họa
    regex: str
    flags: int = re.MULTILINE

# ══════════════════════════════════════════════════════
# CATALOG – Heading Level 1
# ══════════════════════════════════════════════════════
_VI = r"[A-ZĐÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂẮẶẦẤẨẪẬÊẾỀỂỄỆÔỐỒỔỖỘƠỚỜỞỠỢƯỨỪỬỮỰa-zđàáâãèéêìíòóôõùúăắặầấẩẫậêếềểễệôốồổỗộơớờởỡợưứừửữự]"

H1_CATALOG: dict[str, PatternDef] = {
    "chuong_so": PatternDef(
        id="chuong_so",
        label="CHƯƠNG + số",
        example="CHƯƠNG 1 – QUY ĐỊNH CHUNG",
        regex=r"^CHƯƠNG\s+(?:[IVXLCDM]+|\d+)\s*[–\-—]?\s*[A-ZĐÀÁẢÃẠ]",
    ),
    "so_cham_0": PatternDef(
        id="so_cham_0",
        label="Số + .0",
        example="1.0 Mục đích",
        regex=rf"^(\d{{1,2}})\.0\s+{_VI}",
    ),
    "roman_upper": PatternDef(
        id="roman_upper",
        label="Số La Mã hoa (I., II., III....)",
        example="I. MỤC ĐÍCH",
        regex=rf"^(?:XC|XL|L?X{{0,3}})(?:IX|IV|V?I{{0,3}})\.\s+{_VI}",
    ),
    "roman_lower": PatternDef(
        id="roman_lower",
        label="Số La Mã thường (i., ii., iii....)",
        example="i. Mục đích",
        regex=rf"^(?:xc|xl|l?x{{0,3}})(?:ix|iv|v?i{{0,3}})\.\s+{_VI}",
    ),
    "phan_so": PatternDef(
        id="phan_so",
        label="PHẦN + số",
        example="PHẦN 1: TỔNG QUAN",
        regex=rf"^PHẦN\s+\d+\s*[:\-–]?\s*[A-ZĐÀÁẢÃẠ]",
    ),
    "muc_so": PatternDef(
        id="muc_so",
        label="MỤC + số",
        example="MỤC 1. Quy định chung",
        regex=rf"^MỤC\s+\d+\s*[.\-–]?\s*{_VI}",
    ),
    "chu_hoa_toan_bo": PatternDef(
        id="chu_hoa_toan_bo",
        label="CHỮ HOA toàn bộ (không số)",
        example="MỤC ĐÍCH VÀ PHẠM VI",
        regex=r"^[A-ZĐÀÁẢÃẠĂẮẶẦẤẨẪẬÊẾỀỂỄỆÔỐỒỔỖỘƠỚỜỞỠỢƯỨỪỬỮỰ\s]{8,}$",
    ),
}

H2_CATALOG: dict[str, PatternDef] = {
    "dieu_so": PatternDef(
        id="dieu_so",
        label="Điều + số",
        example="Điều 1. Mục đích",
        regex=rf"^Điều\s+\d+[\.\s]\s*{_VI}",  # ← fix
    ),
    "so_thap_phan": PatternDef(
        id="so_thap_phan",
        label="Số thập phân (1.1, 2.3...)",
        example="1.1 Phạm vi áp dụng",
        regex=rf"^(\d{{1,2}}\.[1-9]\d*)(?!\.\d)[:\s]\s*{_VI}",
    ),
    "khoan_so": PatternDef(
        id="khoan_so",
        label="Khoản + số",
        example="Khoản 1. Đối tượng áp dụng",
        regex=rf"^Khoản\s+\d+[\.\s]\s*{_VI}",
    ),
    "so_cham": PatternDef(
        id="so_cham",
        label="Số + dấu chấm (1., 2., 3....)",
        example="1. Mục đích",
        regex=rf"^(\d{{1,2}})\.\s+{_VI}",
    ),
    "chu_cai_hoa": PatternDef(
        id="chu_cai_hoa",
        label="Chữ cái hoa (A., B., C....)",
        example="A. Quy định chung",
        regex=rf"^[A-Z]\.\s+{_VI}",
    ),
    "roman_upper": PatternDef(
        id="roman_upper",
        label="Số La Mã hoa (I., II., III....)",
        example="I. MỤC ĐÍCH",
        regex=rf"^(?:XC|XL|L?X{{0,3}})(?:IX|IV|V?I{{0,3}})\.\s+{_VI}",
    ),
    "roman_lower": PatternDef(
        id="roman_lower",
        label="Số La Mã thường (i., ii., iii....)",
        example="i. Mục đích",
        regex=rf"^(?:xc|xl|l?x{{0,3}})(?:ix|iv|v?i{{0,3}})\.\s+{_VI}",
    ),

}

H3_CATALOG: dict[str, PatternDef] = {
    "so_thap_phan_2cap": PatternDef(
        id="so_thap_phan_2cap",
        label="Số thập phân 2 cấp (1.1.1, 6.3.2...)",
        example="6.3.1 Chi tiết thực hiện",
        regex=rf"^(\d{{1,2}}\.[1-9]\d*\.[0-9]+)(?!\.[0-9])[:\s]\s*{_VI}",
    ),
    "chu_cai_thuong": PatternDef(
        id="chu_cai_thuong",
        label="Chữ cái thường (a), b), c)...)",
        example="a) Nội dung chi tiết",
        regex=rf"^[a-z]\)\s+{_VI}",
    ),
    "so_trong_ngoac": PatternDef(
        id="so_trong_ngoac",
        label="Số trong ngoặc ((1), (2)...)",
        example="(1) Nội dung",
        regex=rf"^\(\d+\)\s+{_VI}",
    ),
    "chu_cai_thuong_cham": PatternDef(
        id="chu_cai_thuong_cham",
        label="Chữ cái thường + chấm (a., b., c....)",
        example="a. Nội dung chi tiết",
        regex=rf"^[a-z]\.\s+{_VI}",
    ),
    "diem_chu_cai": PatternDef(
        id="diem_chu_cai",
        label="Điểm + chữ cái",
        example="Điểm a. Nội dung",
        regex=rf"^Điểm\s+[a-z][\.\s]\s*{_VI}",
    ),
}

# ══════════════════════════════════════════════════════
# PRESET – Tổ hợp sẵn cho từng loại tài liệu
# ══════════════════════════════════════════════════════
PRESETS: dict[str, dict] = {
    "iso": {
        "name": "ISO (30/31)",
        "description": "Heading dạng 1.0 / 1.1 / 1.1.1",
        "h1": "so_cham_0",
        "h2": "so_thap_phan",
        "h3": "so_thap_phan_2cap",
    },
    "quyche": {
        "name": "Quy chế hoạt động",
        "description": "Heading dạng CHƯƠNG / Điều",
        "h1": "chuong_so",
        "h2": "dieu_so",
        "h3": None,
    },
    "custom": {
        "name": "Tự định nghĩa",
        "description": "Tự chọn hoặc nhập ví dụ",
        "h1": None,
        "h2": None,
        "h3": None,
    },
}

# ══════════════════════════════════════════════════════
# BUILD – Tổng hợp thành pattern list dùng trong code
# ══════════════════════════════════════════════════════
def build_pattern_list(
    h1_id: str | None = None,
    h2_id: str | None = None,
    h3_id: str | None = None,
    h1_custom_regex: str | None = None,
    h2_custom_regex: str | None = None,
    h3_custom_regex: str | None = None,
) -> list[tuple[int, re.Pattern]]:
    """
    Tổng hợp pattern từ catalog id hoặc custom regex.
    Thứ tự: L3 → L2 → L1 (cụ thể trước, rộng sau).
    """
    def resolve(level_id, custom_regex, catalog) -> re.Pattern | None:
        if custom_regex:
            return re.compile(custom_regex, re.MULTILINE)
        if level_id and level_id in catalog:
            p = catalog[level_id]
            return re.compile(p.regex, p.flags)
        return None

    h1_pat = resolve(h1_id, h1_custom_regex, H1_CATALOG)
    h2_pat = resolve(h2_id, h2_custom_regex, H2_CATALOG)
    h3_pat = resolve(h3_id, h3_custom_regex, H3_CATALOG)

    patterns = []
    if h3_pat: patterns.append((3, h3_pat))
    if h2_pat: patterns.append((2, h2_pat))
    if h1_pat: patterns.append((1, h1_pat))

    return patterns


def build_from_preset(preset_id: str) -> list[tuple[int, re.Pattern]]:
    """Shortcut: build từ preset có sẵn."""
    if preset_id not in PRESETS:
        raise ValueError(f"Preset '{preset_id}' không tồn tại")
    p = PRESETS[preset_id]
    return build_pattern_list(
        h1_id=p.get("h1"),
        h2_id=p.get("h2"),
        h3_id=p.get("h3"),
    )
def pattern_to_dict(p: PatternDef) -> dict:
    return {
        "id": p.id,
        "label": p.label,
        "example": p.example,
        "regex": p.regex
    }