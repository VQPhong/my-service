import os
import re
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from shared.utils.common.poppler_utils import is_heading_md,is_heading

HEADER_NOISE_PATTERNS = [
    r"my-serviceE\s+ROBOTECH\s+CO\.?,?\s*LTD\.?",
    r"SỔ\s+TAY\s+QUY\s+TRÌNH\s+HỆ\s+THỐNG\s+AN\s+(TOÀN|NINH)\s+THÔNG\s+TIN",
    r"Số\s+(TL|QT)\s*:\s*ID-PR\.ISO\.\d+",
    r"Lần\s+(ban\s+hành|bh)\s*:\s*\d+",
    r"Trang\s*:\s*\d+\s*/\s*\d+",
    r"Ngày\s*:\s*\d{1,2}/\d{1,2}/\d{4}",
    r"QUY\s+TRÌNH\s+QUẢN\s+LÝ\s+(TÀI\s+SẢN\s+THÔNG\s+TIN|TÍNH\s+LIÊN\s+TỤC\s+TRONG\s+KINH\s+DOANH)",
    r"QUY\s+CHẾ\s+HOẠT\s+ĐỘNG\s*\n?\s*CÔNG\s+TY\s+TNHH\s+my-serviceE\s+ROBOTECH",
    r"CÔNG\s+TY\s+TNHH\s+my-serviceE\s+ROBOTECH",
    r"^\s*\d+\s*/\s*\d+\s*$",
    r"^\s*-\s*\d+\s*-\s*$",
]

_NOISE_RE = re.compile(
    "|".join(HEADER_NOISE_PATTERNS),
    flags=re.IGNORECASE | re.MULTILINE,
)


def strip_page_noise(text: str) -> str:
    """Xóa header/footer lặp lại, normalize whitespace."""
    text = _NOISE_RE.sub(" ", text)
    text = re.sub(r"^\s*.{0,3}\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
def detect_heading(line: str, patterns: list[tuple[int, re.Pattern]]) -> tuple[int, str] | None:
    """
    Kiểm tra 1 dòng có phải heading không.
    patterns: kết quả từ build_pattern_list() - thứ tự L3 → L2 → L1.
    Trả về (level, text) hoặc None.
    """
    stripped = line.strip()
    if len(stripped) < 3 or len(stripped) > 120:
        return None
    if ' -' in stripped or stripped.endswith('-'):
        return None
    for level, pat in patterns:
        if pat.match(stripped):
            return (level, stripped)
    return None


def load_pdf_with_headings(
        pdf_path: str,
        patterns: list[tuple[int, re.Pattern]],
        file_type: str = "unknown",
) -> list[Document]:
    """
    Load 1 file PDF, strip noise, annotate heading context mỗi trang.

    Args:
        pdf_path:  Đường dẫn đến file PDF.
        patterns:  Kết quả từ build_pattern_list() của project mới.
        file_type: Tùy chọn - gắn vào metadata để debug, mặc định "unknown".

    Returns:
        list[Document] - 1 doc = 1 trang, đã có metadata h1/h2/h3.
    """
    filename = Path(pdf_path).name

    raw_pages = []
    with pdfplumber.open(pdf_path) as pdf:
        total = len(pdf.pages)
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            raw_pages.append(Document(
                page_content=text,
                metadata={
                    "page": i,
                    "page_label": str(i + 1),
                    "total_pages": total,
                    "source": filename,
                }
            ))

    result = []
    for page_doc in raw_pages:
        clean_text = strip_page_noise(page_doc.page_content)

        detected: list[dict] = []
        for line in clean_text.splitlines():
            h = detect_heading(line, patterns)
            if h:
                detected.append({"level": h[0], "text": h[1]})

        last_h1 = next((h["text"] for h in reversed(detected) if h["level"] == 1), None)
        last_h2 = next((h["text"] for h in reversed(detected) if h["level"] == 2), None)
        last_h3 = next((h["text"] for h in reversed(detected) if h["level"] == 3), None)

        page_doc.page_content = clean_text
        page_doc.metadata.update({
            "source": filename,
            "file_type": file_type,
            "detected_headings": [h["text"] for h in detected],
            "h1": last_h1,
            "h2": last_h2,
            "h3": last_h3,
        })
        result.append(page_doc)

    return result


def load_all_pdfs(
        pdf_dir: str,
        patterns: list[tuple[int, re.Pattern]],
        file_type: str = "unknown",
) -> list[Document]:
    """
    Load tất cả PDF trong thư mục với cùng 1 bộ patterns.
    Nếu mỗi file cần patterns riêng, gọi load_pdf_with_headings() trực tiếp.
    """
    docs = []
    pdf_files = sorted(Path(pdf_dir).glob("**/*.pdf"))
    print(f"📂 Tìm thấy {len(pdf_files)} file PDF trong '{pdf_dir}'")

    for path in pdf_files:
        print(f"   ↳ {path.name}")
        pages = load_pdf_with_headings(str(path), patterns, file_type)
        docs.extend(pages)
        print(f"      {len(pages)} trang loaded")

    print(f"\n📄 Tổng: {len(docs)} trang")
    return docs

def _split_by_headings(
        text: str,
        patterns: list[tuple[int, re.Pattern]],
) -> list[dict]:
    """Tách text thành sections, mỗi section bắt đầu tại 1 heading."""
    lines = text.splitlines()
    sections = []

    current_level = 0
    current_heading = None
    current_lines: list[str] = []

    for line in lines:
        h = detect_heading(line, patterns)
        if h:
            if current_lines:
                sections.append({
                    "level": current_level,
                    "heading": current_heading,
                    "content": "\n".join(current_lines).strip(),
                })
            current_level = h[0]
            current_heading = h[1]
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines:
        sections.append({
            "level": current_level,
            "heading": current_heading,
            "content": "\n".join(current_lines).strip(),
        })

    return sections


def chunk_with_heading_propagation(
        docs: list[Document],
        patterns: list[tuple[int, re.Pattern]],
        chunk_size: int = 700,
        chunk_overlap: int = 120,
) -> list[Document]:
    """
    Chunk documents với heading propagation.

    ⚠️  chunk_size=700, chunk_overlap=120 phải khớp với lúc build index gốc.
        Thay đổi sẽ làm lệch độ dài chunk → ảnh hưởng retrieval.

    Args:
        docs:         Output từ load_pdf_with_headings() / load_all_pdfs().
        patterns:     Kết quả từ build_pattern_list().
        chunk_size:   Giữ nguyên 700.
        chunk_overlap: Giữ nguyên 120.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "! ", "? "],
    )

    final_chunks: list[Document] = []
    chunk_id = 0

    current_h1: str | None = None
    current_h2: str | None = None
    current_h3: str | None = None
    prev_file: str = ""

    for doc in docs:
        filename = doc.metadata.get("source", "")
        file_type = doc.metadata.get("file_type", "unknown")

        # Reset heading context khi sang file mới
        if filename != prev_file:
            current_h1 = current_h2 = current_h3 = None
            prev_file = filename

        sections = _split_by_headings(doc.page_content, patterns)

        for section in sections:
            level = section["level"]
            heading = section["heading"]
            content = section["content"]

            if not content.strip():
                continue

            if level == 1:
                current_h1 = heading
                current_h2 = None
                current_h3 = None
            elif level == 2:
                current_h2 = heading
                current_h3 = None
            elif level == 3:
                current_h3 = heading

            for sub in splitter.split_text(content):
                if not sub.strip():
                    continue

                first_line = sub.strip().splitlines()[0]
                first_is_heading = bool(detect_heading(first_line, patterns))

                prefix_parts: list[str] = []
                if not first_is_heading:
                    for val in [current_h1, current_h2, current_h3]:
                        if val:
                            prefix_parts.append(val)

                full_text = (
                    "\n".join(prefix_parts) + "\n" + sub.strip()
                    if prefix_parts else sub.strip()
                )

                final_chunks.append(Document(
                    page_content=full_text,
                    metadata={
                        "chunk_id": chunk_id,
                        "source": filename,
                        "file_type": file_type,
                        "h1": current_h1,
                        "h2": current_h2,
                        "h3": current_h3,
                        "content_type": "text",
                        "language": "vi",
                        "heading_context": " > ".join(
                            filter(None, [current_h1, current_h2, current_h3])
                        ),
                    }
                ))
                chunk_id += 1

    return final_chunks
## trường hợp upload file md
def chunk_markdown_with_heading_propagation(
    docs: list[Document],
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[Document]:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", "! ", "? "],
    )

    final_chunks = []
    chunk_id = 0

    for doc in docs:                # ← loop qua list[Document] như hàm kia
        source = doc.metadata.get("source", "unknown")
        content = doc.page_content

        current_h1 = None
        current_h2 = None
        current_h3 = None

        sub_docs = [Document(page_content=content, metadata={"source": source})]
        chunks = splitter.split_documents(sub_docs)

        for chunk in chunks:
            text = chunk.page_content.strip()
            if not text:
                continue

            lines = text.splitlines()
            first_lines = lines[:3] if lines else []

            for line in first_lines:
                line = line.strip()
                if not line:
                    continue
                if is_heading_md(line):
                    level = len(line) - len(line.lstrip('#'))
                    heading_text = line.lstrip('#').strip()
                    if level == 1:
                        current_h1 = heading_text
                        current_h2 = None
                        current_h3 = None
                    elif level == 2:
                        current_h2 = heading_text
                        current_h3 = None
                    elif level == 3:
                        current_h3 = heading_text
                    break

            first_is_heading = bool(lines and is_heading_md(lines[0].strip()))

            prefix_parts = []
            if not first_is_heading:
                for val in [current_h1, current_h2, current_h3]:
                    if val:
                        prefix_parts.append(val)

            full_text = (
                "\n".join(prefix_parts) + "\n" + text
                if prefix_parts else text
            )

            final_chunks.append(Document(
                page_content=full_text,
                metadata={
                    "chunk_id": chunk_id,
                    "source": source,
                    "file_type": "md",
                    "h1": current_h1,
                    "h2": current_h2,
                    "h3": current_h3,
                    "content_type": "text",
                    "language": "vi",
                    "heading_context": " > ".join(
                        filter(None, [current_h1, current_h2, current_h3])
                    ),
                }
            ))
            chunk_id += 1

    return final_chunks

## Trường hợp truyền thẳng nội dung:
def chunk_markdown_with_heading_text_propagation(
    content: str,
    source: str,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[Document]:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
            "\n## ", "\n### ",
            "\n\n", "\n",
            ". ", "! ", "? "
        ],
    )

    docs = [Document(
        page_content=content,
        metadata={"source": source}
    )]

    chunks = splitter.split_documents(docs)

    final_chunks = []
    chunk_id = 0

    current_h1 = None
    current_h2 = None
    current_h3 = None

    for chunk in chunks:
        text = chunk.page_content.strip()
        lines = text.splitlines()

        # ── detect heading trong vài dòng đầu ─────────
        first_lines = lines[:3] if lines else []

        for line in first_lines:
            line = line.strip()
            if not line:
                continue

            if is_heading_md(line):
                level = len(line) - len(line.lstrip('#'))
                heading_text = line.lstrip('#').strip()

                if level == 1:
                    current_h1 = heading_text
                    current_h2 = None
                    current_h3 = None
                elif level == 2:
                    current_h2 = heading_text
                    current_h3 = None
                elif level == 3:
                    current_h3 = heading_text

                break  # chỉ lấy heading đầu tiên

        # ── kiểm tra chunk có bắt đầu bằng heading không ──
        first_is_heading = (
            lines and is_heading_md(lines[0].strip())
        )

        prefix_parts = []
        if not first_is_heading:
            for val in [current_h1, current_h2, current_h3]:
                if val:
                    prefix_parts.append(val)

        full_text = (
            "\n".join(prefix_parts) + "\n" + text
            if prefix_parts else text
        )

        # ── metadata chuẩn ───────────────────────────
        metadata = {
            "chunk_id": chunk_id,
            "source": source,
            "file_type": "md",
            "h1": current_h1,
            "h2": current_h2,
            "h3": current_h3,
            "content_type": "text",
            "language": "vi",
            "heading_context": " > ".join(
                filter(None, [current_h1, current_h2, current_h3])
            ),
        }

        final_chunks.append(Document(
            page_content=full_text,
            metadata=metadata
        ))

        chunk_id += 1
    return final_chunks

