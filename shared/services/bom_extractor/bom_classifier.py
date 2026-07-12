import re
from typing import List, Tuple, Dict, Any

from shared.schemas.bom_extractor.bom_schemas import BomItem

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MIN_CONFIDENCE = 0.15   # loại items có confidence thấp hơn ngưỡng này
DEDUP_IOU_THRESHOLD = 0.3  # IoU > ngưỡng → coi là duplicate

# ---------------------------------------------------------------------------
# OCR normalization – sửa các lỗi nhận dạng phổ biến
# ---------------------------------------------------------------------------

_OCR_DIGIT_FIXES = str.maketrans({
    'O': '0', 'o': '0',
    'I': '1', 'l': '1',
    'S': '5',
    'B': '8',
})


def _normalize_ocr(text: str) -> str:
    """
    Sửa lỗi OCR phổ biến trong part number / mã linh kiện.
    Ví dụ: SBO67 → SB067, 1-l827864-6 → 1-1827864-6
    """
    normalized = text

    # 0. Underscore → hyphen
    normalized = normalized.replace('_', '-')
    normalized = re.sub(r'\s*-\s*', '-', normalized)
    normalized = normalized.strip(' -')

    # 0b. II → 11 khi nằm giữa chữ và số/gạch (DFII-6DS → DF11-6DS)
    normalized = re.sub(r'(?<=[A-Z])II(?=[-\d])', '11', normalized)

    # 1. Prefix 2-3 uppercase + phần còn lại có chữ số → sửa O/I/l
    m = re.match(r'^([A-Z]{2,3})(.*)', normalized)
    if m:
        prefix, rest = m.group(1), m.group(2)
        rest_fixed = rest.translate(_OCR_DIGIT_FIXES)
        normalized = prefix + rest_fixed
        if normalized != text:
            return normalized

    # 2. Dạng số-số: sửa O→0, I/l→1 trong toàn bộ
    if re.search(r'\d', normalized):
        result = list(normalized)
        for i in range(len(result) - 1):
            if result[i] in 'OoIl' and result[i + 1].isdigit():
                result[i] = _OCR_DIGIT_FIXES.get(result[i], result[i])
        for i in range(1, len(result)):
            if result[i] in 'OoIl' and result[i - 1].isdigit():
                result[i] = _OCR_DIGIT_FIXES.get(result[i], result[i])
        normalized = ''.join(result)

    return normalized


# ---------------------------------------------------------------------------
# Variant generation: hoán đổi I↔1, O↔0, l↔1 để thử match khi OCR nhầm
# ---------------------------------------------------------------------------
_AMBIG_SWAP = {'I': '1', '1': 'I', 'O': '0', '0': 'O', 'l': '1', 'o': '0'}


def _generate_ocr_variants(text: str, max_ambiguous: int = 4) -> List[str]:
    """
    Sinh các biến thể bằng cách hoán đổi ký tự dễ nhầm lẫn (I↔1, O↔0, l↔1).
    - <= max_ambiguous vị trí: sinh tất cả tổ hợp (2^n - 1 variants)
    - > max_ambiguous: bulk swap (tất cả letters→digits, tất cả digits→letters)
    Trả về list variants KHÔNG bao gồm text gốc.
    """
    positions = [i for i, c in enumerate(text) if c in _AMBIG_SWAP]
    if not positions:
        return []

    # Quá nhiều → bulk swap thay vì tổ hợp
    if len(positions) > max_ambiguous:
        variants = set()

        # Bulk 1: tất cả letters → digits (I→1, O→0, l→1, o→0)
        chars = list(text)
        for pos in positions:
            if chars[pos] in 'IlOo':
                chars[pos] = _AMBIG_SWAP[chars[pos]]
        v = ''.join(chars)
        if v != text:
            variants.add(v)

        # Bulk 2: tất cả digits → letters (1→I, 0→O)
        chars = list(text)
        for pos in positions:
            if chars[pos] in '10':
                chars[pos] = _AMBIG_SWAP[chars[pos]]
        v = ''.join(chars)
        if v != text:
            variants.add(v)

        return list(variants)

    # Ít → sinh tất cả tổ hợp (2^n - 1 variants, bỏ bản gốc)
    variants = set()
    for mask in range(1, 1 << len(positions)):
        chars = list(text)
        for bit, pos in enumerate(positions):
            if mask & (1 << bit):
                chars[pos] = _AMBIG_SWAP[chars[pos]]
        variant = ''.join(chars)
        if variant != text:
            variants.add(variant)

    return list(variants)


# ---------------------------------------------------------------------------
# Dọn dẹp ký tự rác ở đầu/cuối text OCR
# ---------------------------------------------------------------------------
_EDGE_JUNK = re.compile(r'^[\s<>\[\]{}()\'\",:;!?*#]+|[\s<>\[\]{}()\'\",:;!?*#]+$')


def _clean_ocr_edges(text: str) -> str:
    """Loại bỏ ký tự rác ở đầu/cuối + underscore→hyphen (OCR thường nhầm)."""
    cleaned = text.replace('_', '-')
    return _EDGE_JUNK.sub('', cleaned)


# ---------------------------------------------------------------------------
# Patterns cần IGNORE (lọc trước, không đưa vào BOM)
# ---------------------------------------------------------------------------
IGNORE_PATTERNS = [
    # --- Signal names (mở rộng) ---
    re.compile(r'\b(?:IN|OUT|TX|RX|TXD|RXD|SDA|SCL|MISO|MOSI|SCK|CLK|RST|CS|SS|P|E)\d+\b'),
    # --- Pin index ---
    re.compile(r'\b\d+[AB]\b'),
    # --- Connector / component reference designators (mở rộng) ---
    re.compile(r'\b(?:CN|J|JP|X|CCN|GCN|EP)\d+\b'),
    # --- Assembly instruction ---
    re.compile(r'\bstrip\s+\d+\s*mm\b', re.IGNORECASE),
    # --- Interface protocol ---
    re.compile(r'\bRS-?232[A-Z]?\b', re.IGNORECASE),
    # --- Connector pitch suffix ---
    re.compile(r'-ST-\d+[\.,]\d+\b'),

    # --- Description text (Vietnamese + English) ---
    re.compile(r'\bcable\s+di\s', re.IGNORECASE),               # "cable đi kèm"
    re.compile(r'\b[Aa]\w+d\s+cable\b'),                         # Attached/Aitgched/Attoched cable
    re.compile(r'\bcable\s+carrier\b', re.IGNORECASE),
    re.compile(r'\bLAN\s+cable\b', re.IGNORECASE),

    # --- Notes / instructions ---
    re.compile(r'\b[Aa][IiLl1]{1,2}\s+wires?\s', re.IGNORECASE), # "All/AIl wires should be..."
    re.compile(r'\b(?:tit|tat)\s+ca\s', re.IGNORECASE),          # "Tất cả dây là..." (Vietnamese)
    re.compile(r'\binsulate\b', re.IGNORECASE),                   # "Insulate the wire..."
    re.compile(r'\bunless\s+otherwise\b', re.IGNORECASE),         # "unless otherwise specified"
    re.compile(r'\bfor\s+CCN\w*\b.*\buse\b', re.IGNORECASE),     # "For CCN107, use..."
    re.compile(r'\bVoi\s+CCN', re.IGNORECASE),                    # "Với CCN107" (Vietnamese)
    re.compile(r'\bnote\s+\d', re.IGNORECASE),                    # "Note 4"
    re.compile(r'^\s*\*\d+\s*:'),                                 # "*1:", "*2:", "*3:"
    re.compile(r'\bpin[s]?\s+(?:for|cho)\b', re.IGNORECASE),      # "pins for 28AWG", "pin cho"
    re.compile(r'\bheat\s+shrink\b', re.IGNORECASE),              # "Jck heat shrink tube." (note)

    # --- Drawing metadata ---
    re.compile(r'\b(?:COPIED|CHECKED|APPROVED|DRAWN)\s+BY\b', re.IGNORECASE),
    re.compile(r'\bASSY\b'),
    re.compile(r'\d{4}/\d{2}/\d{2}\b'),                           # date 2024/06/03

    # --- Reference designators that resemble parts ---
    re.compile(r'\bRG-CN\d+', re.IGNORECASE),                     # RG-CN1, RG-CN2Ra

    # --- Battery / non-BOM references ---
    re.compile(r'\bBAT-?\d*\b', re.IGNORECASE),                   # BAT-2, BAT1, BAT

    # --- Labels / descriptions (not part numbers) ---
    re.compile(r'\bHCL\s*#\s*\d+\b', re.IGNORECASE),             # HCL #0, HCL #1 (harness config label)
    re.compile(r'\bD-sub\b', re.IGNORECASE),                      # "D-sub 9 pin" (type description)
    re.compile(r'^(?:receptacle|housing|plug|tab\s+housing)s?\s*$', re.IGNORECASE),  # standalone descriptions
]

# ---------------------------------------------------------------------------
# BOM patterns theo thứ tự ưu tiên (first match wins)
# ---------------------------------------------------------------------------
BOM_PATTERNS: List[Dict[str, Any]] = [
    # --- Connector part numbers (TE, Molex, ...) ---
    {
        # TE: 1-1827864-6, Molex: 53258-0429, WAGO: 890-712
        "name": "part_number_hyphen",
        "category": "connector",
        "pattern": re.compile(r'\b\d{1,5}-\d{3,7}(?:-\d{1,3})?\b'),
        "color_bgr": [0, 0, 255],        # đỏ
        "min_match_len": 7,              # loại truncated: "1-1827" (6 chars)
    },
    {
        # Phoenix Contact terminal block: MSTB2.5HC/2, MSTBV2.5/4
        "name": "terminal_block",
        "category": "connector",
        "pattern": re.compile(r'\bMSTB\w?\d[\w\.\,]*(?:/\d+)?\b', re.IGNORECASE),
        "color_bgr": [180, 105, 255],    # hot pink
    },
    {
        # Device / module model: RC-550-G5C3-A, RD-S28M-ABS-A, RFV-S015P02, GRFC-4
        # Yêu cầu: 2-4 chữ + dấu gạch + ít nhất 1 chữ số trong segment
        "name": "device_module",
        "category": "part",
        "pattern": re.compile(
            r'\b[A-Z]{2,4}-(?=[A-Z0-9]*\d)[A-Z0-9]{1,7}(?:-[A-Z0-9]{1,5}){0,3}\b',
            re.IGNORECASE,
        ),
        "color_bgr": [0, 140, 255],      # dark orange
    },
    {
        # Manufacturer part: ZCAT2017-0930, SSX1015, RMD52-A
        # min_match_len=7 để loại OCR rác ngắn (EP24, PSK18, GCN19...)
        "name": "manufacturer_part",
        "category": "connector",
        "pattern": re.compile(r'\b[A-Z]{2,}\d{2,}(?:-[A-Z0-9]+)*\b'),
        "color_bgr": [255, 0, 0],        # xanh dương
        "min_match_len": 7,
    },
    {
        "name": "connector_series",
        "category": "connector",
        "pattern": re.compile(r'\b(?:RJ|USB|DF|SMH|XH|PH)\d*[-A-Z0-9]*\b'),
        "color_bgr": [0, 255, 0],        # xanh lá
    },
    {
        # Full cable spec: EXT-2 20276 3Px26AWG, UTP-5 20276 2Px28AWG
        "name": "cable_full_spec",
        "category": "cable",
        "pattern": re.compile(
            r'\b[A-Z]{2,6}[-/]\S+\s+\d{4,5}\s+\d+[Pp][xX×]?\d{1,2}\s*AWG\b',
            re.IGNORECASE,
        ),
        "color_bgr": [0, 220, 220],
    },
    {
        # Wire spec with color: Y/G 12AWG, BK/WH 20AWG
        "name": "wire_color_awg",
        "category": "cable",
        "pattern": re.compile(r'\b[A-Z]{1,3}/[A-Z]{1,2}\s+\d{1,2}\s*AWG\b', re.IGNORECASE),
        "color_bgr": [0, 200, 200],      # dark yellow
    },
    {
        # BW 2x20AWG, 3x16AWG
        "name": "cable_awg_spec",
        "category": "cable",
        "pattern": re.compile(r'\b[A-Z]{0,3}\s*\d+[xX]\d{1,2}\s*AWG\b', re.IGNORECASE),
        "color_bgr": [0, 255, 255],      # vàng
    },
    {
        "name": "awg_standalone",
        "category": "cable",
        "pattern": re.compile(r'\b\d{1,2}\s*AWG\b', re.IGNORECASE),
        "color_bgr": [0, 165, 255],      # cam
    },
    {
        "name": "multicore_cable_mm2",
        "category": "cable",
        "pattern": re.compile(r'\b\d+[xX]\d+(?:\.\d+)?mm\u00b2\b'),
        "color_bgr": [128, 0, 128],      # tím
    },
    {
        "name": "ul_cable_style",
        "category": "cable",
        "pattern": re.compile(r'\bUL\s*\d{3,5}\b'),
        "color_bgr": [255, 255, 0],      # cyan
    },
    {
        # 2464-1007, 2464-1007/2A
        "name": "cable_type_style",
        "category": "cable",
        "pattern": re.compile(r'\b\d{3,5}-\d{3,5}(?:/\d+[A-Z]?)?\b'),
        "color_bgr": [255, 0, 255],      # magenta
    },
    {
        # SB067, SB067-1, SB084
        "name": "harness_assembly",
        "category": "part",
        "pattern": re.compile(r'\b[A-Z]{2}\d{2,4}(?:-\d+)?\b'),
        "color_bgr": [42, 42, 165],      # nâu
    },
    {
        "name": "heat_shrink_tube",
        "category": "accessory",
        "pattern": re.compile(r'\b(?:UL\s*)?TUBE\b', re.IGNORECASE),
        "color_bgr": [230, 216, 173],
    },
    {
        "name": "terminal_crimp",
        "category": "part",
        "pattern": re.compile(r'\b(?:terminal|crimp|lug)\b', re.IGNORECASE),
        "color_bgr": [203, 192, 255],
    },
    {
        # HLC #0, SCR #4
        "name": "hardware_spec",
        "category": "accessory",
        "pattern": re.compile(r'\b[A-Z]{2,4}\s*#\s*\d+\b', re.IGNORECASE),
        "color_bgr": [130, 130, 130],    # gray
    },
    {
        # Wire color: chỉ match khi TOÀN BỘ text là mã màu
        # WH, RD, BK/WH, RD,GN,YL
        "name": "wire_color_code",
        "category": "cable",
        "pattern": re.compile(
            r'^\s*(?:BL|BK|BR|WH|RD|GN|YL|GY|PK|VT)'
            r'(?:\s*[,/+]\s*(?:BL|BK|BR|WH|RD|GN|YL|GY|PK|VT))*\s*$'
        ),
        "color_bgr": [144, 238, 144],
    },
    {
        # Y/G, BK/WH (cho phép 1 ký tự trước /)
        "name": "color_combination",
        "category": "cable",
        "pattern": re.compile(r'\b[A-Z]{1,3}/[A-Z]{1,2}\b'),
        "color_bgr": [75, 0, 130],
    },
    {
        "name": "shield_cable",
        "category": "cable",
        "pattern": re.compile(r'\b(?:shield|shielded|STP|FTP)\b', re.IGNORECASE),
        "color_bgr": [0, 100, 0],
    },
    {
        "name": "cable_assembly_desc",
        "category": "part",
        "pattern": re.compile(r'\b[A-Z]{2}\d+\s*(?:attached|cable)\b', re.IGNORECASE),
        "color_bgr": [128, 128, 0],
    },
    {
        "name": "cable_gauge_metric",
        "category": "cable",
        "pattern": re.compile(r'\b\d+(?:\.\d+)?\s*mm\u00b2\b'),
        "color_bgr": [0, 0, 128],
    },
    {
        "name": "ferrule_sleeve",
        "category": "accessory",
        "pattern": re.compile(r'\b(?:ferrule|sleeve|boot)\b', re.IGNORECASE),
        "color_bgr": [255, 127, 80],
    },
    # cable_type_desc đã bị loại: \b(?:cable|cord|wire)\b quá chung,
    # gây rất nhiều false positive (cable di kem, Attached cable, LAN cable...).
    # Các cable cụ thể đã được bắt bởi AWG, UL, mm², part_number patterns.
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_ignored(text: str) -> bool:
    for pat in IGNORE_PATTERNS:
        if pat.search(text):
            return True
    return False


def _find_ignored_by(text: str) -> str | None:
    """Trả về regex pattern string gây ra ignore, hoặc None."""
    for pat in IGNORE_PATTERNS:
        if pat.search(text):
            return pat.pattern
    return None


def _try_match(text: str) -> Tuple[Dict[str, Any], str] | None:
    """
    Thử match text vào BOM_PATTERNS.
    Trả về (pattern_dict, matched_text) - chỉ phần regex match, không phải full text.
    Ngăn trailing garbage như "1-1827864-3  RCNI" → chỉ lấy "1-1827864-3".
    """
    for bom in BOM_PATTERNS:
        m = bom["pattern"].search(text)
        if m:
            matched = m.group()
            min_len = bom.get("min_match_len", 0)
            if min_len and len(matched) < min_len:
                continue
            return bom, matched
    return None


# ---------------------------------------------------------------------------
# Post-classification dedup – loại duplicate tại cùng vị trí
# ---------------------------------------------------------------------------

def _bbox_rect(bbox: List[List[int]]) -> Tuple[int, int, int, int]:
    """4-point bbox → (x1, y1, x2, y2)."""
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return min(xs), min(ys), max(xs), max(ys)


def _rect_iou(a: Tuple, b: Tuple) -> float:
    """IoU giữa hai rect (x1, y1, x2, y2)."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = max((ax2 - ax1) * (ay2 - ay1), 1)
    area_b = max((bx2 - bx1) * (by2 - by1), 1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _dedup_classified(items: List[BomItem]) -> List[BomItem]:
    """
    Loại bỏ các BomItem trùng lặp tại cùng vị trí (IoU > threshold).
    Giữ item có confidence cao nhất. Không yêu cầu text giống nhau
    vì OCR có thể đọc ra nhiều biến thể khác nhau cho cùng vùng text.
    """
    if len(items) < 2:
        return items

    sorted_items = sorted(items, key=lambda x: x.confidence, reverse=True)
    kept: List[BomItem] = []
    kept_rects: List[Tuple] = []

    for item in sorted_items:
        rect = _bbox_rect(item.bbox)
        is_dup = False
        for kr in kept_rects:
            if _rect_iou(rect, kr) > DEDUP_IOU_THRESHOLD:
                is_dup = True
                break
        if not is_dup:
            kept.append(item)
            kept_rects.append(rect)

    return kept


# ---------------------------------------------------------------------------
# Main classification
# ---------------------------------------------------------------------------

def classify_texts(
    ocr_results: List[Tuple]
) -> Tuple[List[BomItem], List[Dict[str, Any]]]:
    """
    Phân loại kết quả OCR thành BOM items.
    Pipeline:
      1. Lọc confidence thấp
      2. Dọn dẹp ký tự rác đầu/cuối
      3. Kiểm tra IGNORE patterns
      4. Match BOM patterns (thử cleaned → normalized → variant)
      5. Dedup các items trùng vị trí

    raw_all chứa trace đầy đủ từng bước xử lý cho mỗi block, phục vụ debug.
    """
    classified: List[BomItem] = []
    raw_all: List[Dict[str, Any]] = []

    for idx, (bbox_pts, text, confidence) in enumerate(ocr_results):
        bbox = [[int(pt[0]), int(pt[1])] for pt in bbox_pts]
        conf = round(float(confidence), 4)

        raw_entry: Dict[str, Any] = {
            "block_id": idx,
            "raw_text": text,
            "bbox": bbox,
            "confidence": conf,
            # Pipeline trace - từng bước xử lý
            "cleaned": None,
            "normalized": None,
            "variant_matched": None,
            # Result
            "status": None,
            "matched_by": None,      # "cleaned" / "normalized" / "variant"
            "matched_text": None,
            "pattern_name": None,
            "category": None,
            "ignored_by": None,
        }

        # 1. Lọc confidence quá thấp
        if confidence < MIN_CONFIDENCE:
            raw_entry["status"] = "low_confidence"
            raw_all.append(raw_entry)
            continue

        # 2. Dọn dẹp ký tự rác đầu/cuối
        cleaned = _clean_ocr_edges(text)
        raw_entry["cleaned"] = cleaned

        if not cleaned:
            raw_entry["status"] = "empty_after_clean"
            raw_all.append(raw_entry)
            continue

        # 2b. Reject garbled text: chứa <> ở giữa = merge nhiều dòng pin/signal
        if re.search(r'\w[<>]\w', cleaned):
            raw_entry["status"] = "garbled"
            raw_all.append(raw_entry)
            continue

        # 3. Kiểm tra IGNORE (dùng text đã clean)
        ignored_by = _find_ignored_by(cleaned)
        if ignored_by is not None:
            raw_entry["status"] = "ignored"
            raw_entry["ignored_by"] = ignored_by
            raw_all.append(raw_entry)
            continue

        # 4. Thử match text đã clean trước
        bom, matched_text = None, cleaned
        result = _try_match(cleaned)
        if result:
            bom, matched_text = result
            raw_entry["matched_by"] = "cleaned"

        # 5. Nếu không khớp → thử text đã normalize
        norm = cleaned
        if bom is None:
            norm = _normalize_ocr(cleaned)
            if norm != cleaned:
                raw_entry["normalized"] = norm
                result = _try_match(norm)
                if result:
                    bom, matched_text = result
                    raw_entry["matched_by"] = "normalized"

        # 6. Nếu vẫn không khớp → thử hoán đổi I↔1, O↔0 (OCR dễ nhầm)
        if bom is None:
            base = norm if norm != cleaned else cleaned
            for variant in _generate_ocr_variants(base):
                if _is_ignored(variant):
                    continue
                result = _try_match(variant)
                if result:
                    bom, matched_text = result
                    raw_entry["variant_matched"] = variant
                    raw_entry["matched_by"] = "variant"
                    break

        if bom is not None:
            item = BomItem(
                text=matched_text,
                type=bom["name"],
                category=bom["category"],
                bbox=bbox,
                confidence=conf,
                color_bgr=bom["color_bgr"],
            )
            classified.append(item)
            raw_entry["status"] = "classified"
            raw_entry["matched_text"] = matched_text
            raw_entry["pattern_name"] = bom["name"]
            raw_entry["category"] = bom["category"]
        else:
            raw_entry["status"] = "unmatched"

        raw_all.append(raw_entry)

    # 7. Dedup classified items tại cùng vị trí
    classified = _dedup_classified(classified)

    return classified, raw_all
