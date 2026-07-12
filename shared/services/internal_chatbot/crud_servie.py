import os
import re
from shared.utils.internal_chatbot.pipline import summarize_all_files
from shared.core.internal_chatbot.config import *
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from shared.services.internal_chatbot.pdf_loader import *
from shared.services.internal_chatbot.faiss_manager import clone_index,safe_swap_index,cleanup_temp
from pathlib import Path
import hashlib
import shutil
import json
from collections import defaultdict


def _hash_chunk(doc) -> str:
    return hashlib.md5(doc.page_content.encode()).hexdigest()

def add_to_vectordb(
        patterns: list[tuple[int, re.Pattern]],
        pdf_path: str | None = None,
        pdf_paths: list[str] | None = None,
        pdf_dir: str | None = None,
        file_type: str = "unknown",
        original_names: list[str] | None = None,
) -> None:

    print("🚀 Bắt đầu thêm thông tin")

    if not patterns:
        raise ValueError("patterns rỗng")
    if not any([pdf_path, pdf_paths, pdf_dir]):
        raise ValueError("Cần truyền input")

    TEMP_INDEX_PATH = FAISS_INDEX_PATH.parent / (FAISS_INDEX_PATH.name + "_tmp")

    try:
        # ─────────────────────────────
        # 0. CLONE INDEX
        # ─────────────────────────────
        clone_index(FAISS_INDEX_PATH, TEMP_INDEX_PATH)

        # ─────────────────────────────
        # 1. LOAD DATA
        # ─────────────────────────────
        pages = []

        if pdf_path:
            pages = load_pdf_with_headings(pdf_path, patterns, file_type)

        elif pdf_paths:
            for i, path in enumerate(pdf_paths):

                original_name = (
                    original_names[i]
                    if original_names and i < len(original_names)
                    else os.path.basename(path)
                )

                file_name = original_name.rsplit(".", 1)[0].upper()

                loaded_pages = load_pdf_with_headings(path, patterns, file_type)

                for p in loaded_pages:
                    p.metadata["source"] = file_name

                pages.extend(loaded_pages)

        elif pdf_dir:
            pages = load_all_pdfs(pdf_dir, patterns, file_type)

        if not pages:
            print("⚠️ Không có dữ liệu")
            return

        # ─────────────────────────────
        # 2. CHUNK
        # ─────────────────────────────
        chunks = chunk_with_heading_propagation(
            pages,
            patterns,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        data = chunks_to_json(chunks)

        print(f"✂️ Chunks: {len(chunks)}")

        # ─────────────────────────────
        # 3. GROUP CHUNKS (OPTIMIZATION KEY)
        # ─────────────────────────────
        new_map = {}
        for c in chunks:
            src = c.metadata.get("source", "")
            new_map.setdefault(src, set()).add(c.page_content)

        chunk_map = {}
        for c in chunks:
            src = c.metadata.get("source", "")
            chunk_map.setdefault(src, []).append(c)

        # ─────────────────────────────
        # 4. EMBEDDING
        # ─────────────────────────────
        embeddings = OllamaEmbeddings(
            model=EMBEDDING_MODEL,
            base_url=OLLAMA_BASE_URL
        )

        # ─────────────────────────────
        # 5. LOAD TEMP INDEX
        # ─────────────────────────────
        if os.path.exists(TEMP_INDEX_PATH):
            db = FAISS.load_local(
                TEMP_INDEX_PATH,
                embeddings,
                allow_dangerous_deserialization=True,
            )
        else:
            db = None

        # ─────────────────────────────
        # 6. UPSERT LOGIC (O(n) FIXED)
        # ─────────────────────────────
        final_chunks = []

        if db:

            existing_docs = list(db.docstore._dict.items())

            old_map = {}
            for doc_id, doc in existing_docs:
                src = doc.metadata.get("source", "")
                old_map.setdefault(src, set()).add(doc.page_content)

            for src, new_contents in new_map.items():

                old_contents = old_map.get(src, set())

                added = new_contents - old_contents
                removed = old_contents - new_contents

                # ── DELETE removed ──
                if removed:
                    ids_to_delete = [
                        doc_id
                        for doc_id, doc in existing_docs
                        if doc.metadata.get("source") == src
                        and doc.page_content in removed
                    ]

                    if ids_to_delete:
                        db.delete(ids_to_delete)
                        print(f"🗑️ {src}: xóa {len(ids_to_delete)} chunks")

                # ── ADD new (O(1) lookup thanks to chunk_map) ──
                if added:
                    for c in chunk_map.get(src, []):
                        if c.page_content in added:
                            final_chunks.append(c)

        else:
            final_chunks = chunks

        # ─────────────────────────────
        # 7. ADD
        # ─────────────────────────────
        if final_chunks:
            if db:
                db.add_documents(final_chunks)
            else:
                db = FAISS.from_documents(
                    final_chunks,
                    embeddings,
                    normalize_L2=True
                )
        else:
            print("⚠️ Không có chunk mới")

        # ─────────────────────────────
        # 8. SAVE TEMP
        # ─────────────────────────────
        db.save_local(TEMP_INDEX_PATH)

        # ─────────────────────────────
        # 9. SAFE SWAP
        # ─────────────────────────────
        safe_swap_index(FAISS_INDEX_PATH, TEMP_INDEX_PATH)

        print("✅ DONE (optimized safe update)")

        summarize_all_files()
        return data

    except Exception as e:
        print("❌ Error:", e)
        cleanup_temp(TEMP_INDEX_PATH)
        raise

def _get_existing_sources(db: FAISS) -> set[str]:
    """Lấy danh sách tên file đã có trong index."""
    sources = set()
    for doc_id, doc in db.docstore._dict.items():
        src = doc.metadata.get("source", "")
        if src:
            sources.add(src)
    return sources

def delete_by_source(db, source_name):
    ids = []
    for doc_id, doc in db.docstore._dict.items():
        if doc.metadata.get("source") == source_name:
            ids.append(doc_id)

    if not ids:
        print("⚠ Không tìm thấy vector cần xoá")
        return

    db.delete(ids)
    db.save_local(FAISS_INDEX_PATH)
    print(f"🗑 Đã xoá {len(ids)} vector của file {source_name}")

# patterns = build_pattern_list(h1_id="chuong", h2_id="dieu")
#
# # 1 file
# add_to_vectordb(patterns=patterns, pdf_path="tai_lieu.pdf")
#
# # Cả thư mục
# add_to_vectordb(patterns=patterns, pdf_dir="./NewDocs")

## Xử lý thêm trường hợp clone -> update để không gây xung đột khi hỏi

def add_vector_text_db(
        content: str,
        source: str,
) -> None:

    print("🚀 Bắt đầu thêm thông tin markdown")

    if not content:
        raise ValueError("content rỗng")
    if not source:
        raise ValueError("source rỗng")

    TEMP_INDEX_PATH = FAISS_INDEX_PATH.parent / (FAISS_INDEX_PATH.name + "_tmp")

    try:
        # ── 0. Clone index ─────────────────────────
        clone_index(FAISS_INDEX_PATH, TEMP_INDEX_PATH)

        # ── 1. Chunk ──────────────────────────────
        print(f"\n✂️ Chunking...")
        chunks = chunk_markdown_with_heading_text_propagation(
            content=content,
            source=source,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        print(f"   → {len(chunks)} chunks")

        # ── 2. Embed ──────────────────────────────
        embeddings = OllamaEmbeddings(
            model=EMBEDDING_MODEL,
            base_url=OLLAMA_BASE_URL
        )

        # ── 3. Load TEMP DB ───────────────────────
        if os.path.exists(TEMP_INDEX_PATH):
            db = FAISS.load_local(
                TEMP_INDEX_PATH,
                embeddings,
                allow_dangerous_deserialization=True,
            )
        else:
            db = None

        # ── 4. Upsert logic ───────────────────────
        # Build new map
        new_contents = {c.page_content for c in chunks}
        chunk_map = {c.page_content: c for c in chunks}

        if db:
            existing_docs = list(db.docstore._dict.items())

            # Lấy chunk cũ của cùng source
            old_contents = {
                doc.page_content
                for _, doc in existing_docs
                if doc.metadata.get("source") == source
            }

            added = new_contents - old_contents
            removed = old_contents - new_contents

            # Xóa chunk lỗi thời
            if removed:
                ids_to_delete = [
                    doc_id
                    for doc_id, doc in existing_docs
                    if doc.metadata.get("source") == source
                    and doc.page_content in removed
                ]
                if ids_to_delete:
                    db.delete(ids_to_delete)
                    print(f"🗑️ {source}: xóa {len(ids_to_delete)} chunks")

            # Chỉ add chunk mới
            final_chunks = [chunk_map[c] for c in added]
            print(f"✅ Thêm mới {len(final_chunks)} / bỏ qua {len(new_contents) - len(final_chunks)} chunks không đổi")

        else:
            final_chunks = chunks

        # ── 5. Add ───────────────────────────────
        if final_chunks:
            if db:
                db.add_documents(final_chunks)
            else:
                db = FAISS.from_documents(final_chunks, embeddings, normalize_L2=True)
        else:
            print("⚠️ Không có chunk mới")

        # ── 6. Save TEMP ─────────────────────────
        db.save_local(TEMP_INDEX_PATH)

        # ── 7. Swap ──────────────────────────────
        safe_swap_index(FAISS_INDEX_PATH, TEMP_INDEX_PATH)
        summarize_all_files()
        print("✅ Done (safe update)")

    except Exception as e:
        print("❌ Error:", e)
        cleanup_temp(TEMP_INDEX_PATH)


def chunks_to_json(chunks: list[Document]) -> list[dict]:
    """
    Group chunks theo source file, reconstruct markdown cho từng file,
    trả về list dict phù hợp làm API response.
    """

    # Group theo source, giữ thứ tự chunk_id
    print("Bắt đầu convert")
    grouped: dict[str, list[Document]] = defaultdict(list)
    for doc in chunks:
        source = doc.metadata.get("source", "unknown")
        grouped[source].append(doc)

    result = []

    for source, file_chunks in grouped.items():
        # Sort theo chunk_id
        file_chunks.sort(key=lambda d: d.metadata.get("chunk_id", 0))

        md_content = _reconstruct_md(file_chunks)

        result.append({
            "source": source,
            "total_chunks": len(file_chunks),
            "content": md_content,
        })
    print("convert thành công")
    return result


def _reconstruct_md(chunks: list[Document]) -> str:
    lines_out: list[str] = []

    last_h1: str | None = None
    last_h2: str | None = None
    last_h3: str | None = None

    for doc in chunks:
        h1 = doc.metadata.get("h1")
        h2 = doc.metadata.get("h2")
        h3 = doc.metadata.get("h3")

        if h1 and h1 != last_h1:
            lines_out.append(f"\n# {h1}\n")
            last_h1 = h1
            last_h2 = None
            last_h3 = None

        if h2 and h2 != last_h2:
            lines_out.append(f"\n## {h2}\n")
            last_h2 = h2
            last_h3 = None

        if h3 and h3 != last_h3:
            lines_out.append(f"\n### {h3}\n")
            last_h3 = h3

        # Strip tất cả các heading prefix có thể có trong page_content
        text = doc.page_content.strip()

        for heading in [h1, h2, h3]:
            if not heading:
                continue
            # Strip heading ở đầu text (kể cả có newline sau)
            for pattern in [f"{heading}\n", f"{heading} \n", heading]:
                if text.startswith(pattern):
                    text = text[len(pattern):].strip()
                    break

        if text:
            lines_out.append(text + "\n")

    return "\n".join(lines_out)