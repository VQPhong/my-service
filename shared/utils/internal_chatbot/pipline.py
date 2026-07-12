import shared.core.internal_chatbot.config as config
from pathlib import Path
import json
import re
from shared.utils.internal_chatbot.embeddings import *
from collections import defaultdict
from shared.utils.common.poppler_utils import normalize_text
from langchain_core.output_parsers import StrOutputParser
from shared.core.internal_chatbot.prompt import *
from collections import deque
import numpy as np
from langdetect import detect, LangDetectException
import httpx



def build_full_index(db) -> dict:
    index = defaultdict(list)
    for doc in db.docstore._dict.values():
        h1 = doc.metadata.get("h1")
        h2 = doc.metadata.get("h2")
        h3 = doc.metadata.get("h3")
        index[(h1, h2, h3)].append(doc)
    for key in index:
        index[key].sort(key=lambda x: x.metadata.get("chunk_id", 0))
    return index

def load_cache() -> dict:
    if Path(config.SUMMARY_CACHE).exists():
        with open(config.SUMMARY_CACHE, encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_cache(cache: dict):
    with open(config.SUMMARY_CACHE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
def natural_sort_key(s: str):
    return [int(x) if x.isdigit() else x.lower()
            for x in re.split(r'(\d+)', s or "")]

FULL_INDEX = build_full_index(db)

def summarize_all_files():
    db1 = get_db()
    FULL_INDEX = build_full_index(db1)
    cache = load_cache()

    # Lấy danh sách file có trong DB
    sources = set()
    for items in FULL_INDEX.values():
        if items:
            sources.add(items[0].metadata.get("source"))

    for source in sorted(sources):
        if source in cache:
            print(f"✅ {source} (từ cache)")
            continue

        print(f"📝 Đang tóm tắt: {source}")
        cache[source] = summarize_by_section(source)
        save_cache(cache)  # lưu ngay sau mỗi file
        print(f"   Xong!")

    return cache
# def summarize_by_section(source_filename: str) -> str:
#     by_h1 = defaultdict(list)
#     for key, items in FULL_INDEX.items():
#         if not items:
#             continue
#         if items[0].metadata.get("source") != source_filename:
#             continue
#         h1 = key[0]  # key = (h1, h2, h3)
#         if h1:
#             by_h1[h1].extend(items)
#
#     if not by_h1:
#         return f"Không có nội dung để tóm tắt cho {source_filename}"
#
#     summaries = []
#     for h1, chunks in sorted(by_h1.items()):
#         chunks_sorted = sorted(chunks, key=lambda x: x.metadata.get("chunk_id", 0))
#         content = "\n".join(c.page_content for c in chunks_sorted)[:2500]
#
#         p = f"""Tóm tắt ngắn gọn nội dung sau trong 3-5 câu, bằng tiếng Việt:
#
# {content}
#
# Tóm tắt:"""
#         summary = llm.invoke(p).content.strip()
#         summaries.append(f"### {h1}\n{summary}")
#     return "\n\n".join(summaries)




###

def summarize_by_section(source_filename: str) -> str:
    all_chunks = []
    db1 = get_db()
    FULL_INDEX = build_full_index(db1)
    for items in FULL_INDEX.values():
        for item in items:
            if item.metadata.get("source") == source_filename:
                all_chunks.append(item)

    if not all_chunks:
        return f"Không có nội dung để tóm tắt cho {source_filename}"

    all_chunks.sort(key=lambda x: x.metadata.get("chunk_id", 0))

    # Nhóm theo h1, giữ thứ tự xuất hiện (không sort alphabet)
    groups = []
    current_label = None
    current_chunks = []

    for chunk in all_chunks:
        h1 = chunk.metadata.get("h1") or "Nội dung chung"
        if h1 != current_label:
            if current_chunks and current_label:
                groups.append((current_label, current_chunks))
            current_label = h1
            current_chunks = [chunk]
        else:
            current_chunks.append(chunk)

    if current_chunks and current_label:
        groups.append((current_label, current_chunks))

    summaries = []
    for label, chunks in groups:  # giữ nguyên thứ tự chunk_id, không sort
        content = "\n".join(c.page_content for c in chunks)[:3000]
        p = f"""Tóm tắt ngắn gọn nội dung sau trong 3-5 câu, bằng tiếng Việt:

{content}

Tóm tắt:"""
        summary = llm.invoke(p).content.strip()
        summaries.append(f"### {label}\n{summary}")

    return "\n\n".join(summaries)
# ======================================================
# 5. RETRIEVER (MMR thông minh)
# ======================================================
def build_retriever(query: str):
    q = query.lower()

    is_dieu = any(k in q for k in ["điều", "chương"])
    wants_flow = any(k in q for k in ["quy trình", "bước", "flow"])

    if is_dieu:
        k = 15
        # lambda_mult = 0.2
    elif wants_flow:
        k = 15
        # lambda_mult = 0.35
    else:
        k = 15
        # lambda_mult = 0.45

    return db.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )
    # return db.as_retriever(
    #     search_type="similarity",
    #     search_kwargs={
    #         "k": k,
    #         "fetch_k": k ,
    #         # "lambda_mult": lambda_mult,
    #     }
    # )


# def retrieve_context(question: str, source: str = None):
#     retriever = build_retriever(question)
#     docs = retriever.invoke(question)
#
#     if not docs:
#         docs = db.similarity_search(question, k=15)
#
#     matched_keys = {}
#     for d in docs:
#         # Filter theo source nếu có
#         if source and normalize_text(d.metadata.get("source", "").lower()) != normalize_text(source.lower()):
#             continue
#         h1 = d.metadata.get("h1")
#         h2 = d.metadata.get("h2")
#         h3 = d.metadata.get("h3")
#         if h2 is None and h3 is None:
#             continue
#         matched_keys[(h1, h2, h3)] = True
#
#     merged_sections = []
#     for key in matched_keys:
#         items = FULL_INDEX.get(key, [])
#         if not items:
#             continue
#         # Filter FULL_INDEX theo source nếu có
#         if source:
#             items = [i for i in items if normalize_text(i.metadata.get("source", "").lower()) == normalize_text(source.lower())]
#         if not items:
#             continue
#
#         h1, h2, h3 = key
#         content = "\n".join(item.page_content for item in items)
#         section_text = f"""TÀI LIỆU: {items[0].metadata.get("source")}
# CHƯƠNG: {h1}
# ĐIỀU: {h2}
# {f"MỤC: {h3}" if h3 else ""}
#
# NỘI DUNG:
# {content}"""
#         merged_sections.append(section_text)
#
#     return "\n\n".join(merged_sections[:3])

def retrieve_context(question: str, source: str | list[str] | None = None):
    # Chuẩn hóa sources thành list
    if source is None:
        sources = None
    elif isinstance(source, str):
        sources = [normalize_text(source.lower())]
    else:
        sources = [normalize_text(s.lower()) for s in source]

    retriever = build_retriever(question)
    docs = retriever.invoke(question)

    if not docs:
        docs = db.similarity_search(question, k=15)

    matched_keys = {}
    for d in docs:
        if sources and normalize_text(d.metadata.get("source", "").lower()) not in sources:
            continue
        h1 = d.metadata.get("h1")
        h2 = d.metadata.get("h2")
        h3 = d.metadata.get("h3")
        if h2 is None and h3 is None:
            content = d.page_content.strip()
            if len(content) < 100:  # ngưỡng tuỳ chỉnh
                continue
        matched_keys[(h1, h2, h3)] = True

    merged_sections = []
    for key in matched_keys:
        items = FULL_INDEX.get(key, [])
        if not items:
            continue
        if sources:
            items = [i for i in items if normalize_text(i.metadata.get("source", "").lower()) in sources]
        if not items:
            continue

        h1, h2, h3 = key
        content = "\n".join(item.page_content for item in items)
        section_text = f"""TÀI LIỆU: {items[0].metadata.get("source")}
CHƯƠNG: {h1}
ĐIỀU: {h2}
{f"MỤC: {h3}" if h3 else ""}

NỘI DUNG:
{content}"""
        merged_sections.append(section_text)

    return "\n\n".join(merged_sections[:3])

# def rag_answer(question: str, source: str = None):
#     if is_summary_query(question):
#         cache = load_cache()
#         if not cache:
#             return "Chưa có dữ liệu tóm tắt. Chạy summarize_all_files() trước."
#
#         q = normalize_text(question.lower())
#
#         # Nếu truyền source cụ thể
#         if source:
#             src_norm = normalize_text(source.lower())
#             for src, summary in cache.items():
#                 if normalize_text(src.lower()) == src_norm or src_norm in normalize_text(src.lower()):
#                     return f"**{src}**\n\n{summary}"
#
#         for src, summary in cache.items():
#             src_lower = normalize_text(src.lower())
#             if (normalize_text("iso.30") in q or normalize_text("tài sản") in q) and "iso.30" in src_lower:
#                 return f"**{src}**\n\n{summary}"
#             if (normalize_text("iso.31") in q or normalize_text("bcp") in q or normalize_text("liên tục") in q) and "iso.31" in src_lower:
#                 return f"**{src}**\n\n{summary}"
#             if (normalize_text("quy chế") in q or "20241119" in q) and "20241119" in src_lower:
#                 return f"**{src}**\n\n{summary}"
#
#         return "\n\n---\n\n".join(f"**{src}**\n\n{s}" for src, s in cache.items())
#
#     if is_location_query(question):
#         context = retrieve_context(question, source=source)
#         return (
#             RAG_PROMPT_ORIGIN
#             | llm
#             | StrOutputParser()
#         ).invoke({"context": context, "question": question})
#
#     context = retrieve_context(question, source=source)
#     return (
#         RAG_PROMPT_NORMAL
#         | llm
#         | StrOutputParser()
#     ).invoke({"context": context, "question": question})

def rag_answer(question: str, source: str | list[str] | None = None):
    user_lang = detect_lang(question)  # ← detect 1 lần đầu tiên
    print("Ngôn ngữ đang hỏi là: ",user_lang)
    cached = find_cached_answer(question)
    if cached:
        return translate_text(cached, user_lang)  # ← cache lưu bản VI, dịch khi trả

    if is_summary_query(question):
        cache = load_cache()
        if not cache:
            return "Chưa có dữ liệu tóm tắt. Chạy summarize_all_files() trước."

        q = normalize_text(question.lower())

        if source:
            sources_norm = [normalize_text(s.lower()) for s in ([source] if isinstance(source, str) else source)]
            matched = {src: s for src, s in cache.items()
                       if any(sn in normalize_text(src.lower()) for sn in sources_norm)}
            if matched:
                answer = "\n\n---\n\n".join(f"**{src}**\n\n{s}" for src, s in matched.items())
                add_to_cache(question, answer)
                return translate_text(answer, user_lang)  # ←

        for src, summary in cache.items():
            src_lower = normalize_text(src.lower())
            if (normalize_text("iso.30") in q or normalize_text("tài sản") in q) and "iso.30" in src_lower:
                answer = f"**{src}**\n\n{summary}"
                return translate_text(answer, user_lang)  # ←
            if (normalize_text("iso.31") in q or normalize_text("bcp") in q or normalize_text("liên tục") in q) and "iso.31" in src_lower:
                answer = f"**{src}**\n\n{summary}"
                return translate_text(answer, user_lang)  # ←
            if (normalize_text("quy chế") in q or "20241119" in q) and "20241119" in src_lower:
                answer = f"**{src}**\n\n{summary}"
                return translate_text(answer, user_lang)  # ←

        answer = "\n\n---\n\n".join(f"**{src}**\n\n{s}" for src, s in cache.items())
        add_to_cache(question, answer)
        return translate_text(answer, user_lang)  # ←

    if is_location_query(question):
        context = retrieve_context(question, source=source)
        answer = (RAG_PROMPT_ORIGIN | llm | StrOutputParser()).invoke(
            {"context": context, "question": question})
        add_to_cache(question, answer)
        return translate_text(answer, user_lang)  # ←

    context = retrieve_context(question, source=source)
    answer = (RAG_PROMPT_NORMAL | llm | StrOutputParser()).invoke(
        {"context": context, "question": question})
    add_to_cache(question, answer)
    return translate_text(answer, user_lang)  # ←

def is_summary_query(query: str) -> bool:
    q = normalize_text(query.lower())
    keywords = [normalize_text(k) for k in [
        "tóm tắt", "tổng quan", "nội dung chính", "file này có gì",
        "tài liệu này nói về", "overview", "summary", "gồm những gì",
        "có những mục nào", "cấu trúc tài liệu",
    ]]
    return any(k in q for k in keywords)



def is_location_query(query: str) -> bool:
    q = normalize_text(query.lower())
    keywords = [normalize_text(k) for k in [
        "ở đâu", "chỗ nào", "mục nào", "điều nào", "chương nào",
        "nằm ở", "xuất hiện", "được đề cập",
        "quy định ở đâu", "tìm ở đâu",
    ]]
    return any(k in q for k in keywords)
# ================================
#Xử lý cache
# ================================

def load_qa_cache() -> deque:
    if not Path(QA_CACHE_FILE).exists():
        return deque(maxlen=config.MAX_QA_CACHE)
    with open(QA_CACHE_FILE, encoding="utf-8") as f:
        text_data = json.load(f)

    vectors = np.load(QA_EMBED_FILE) if Path(QA_EMBED_FILE).exists() else []
    result = deque(maxlen=config.MAX_QA_CACHE)
    for i, entry in enumerate(text_data):
        result.append({
            **entry,
            "embedding": vectors[i].tolist() if i < len(vectors) else []
        })
    return result

def save_qa_cache(cache: deque):
    entries = list(cache)
    text_data = [{"question": e["question"], "answer": e["answer"]} for e in entries]
    with open(QA_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(text_data, f, ensure_ascii=False, indent=2)
    if entries:
        vectors = np.array([e["embedding"] for e in entries], dtype=np.float32)
        np.save(QA_EMBED_FILE, vectors)

qa_cache = load_qa_cache()


def find_cached_answer(question: str, threshold: float = 0.95) -> str | None:
    if not qa_cache:
        return None
    #convert embedding
    q_vec = np.array(embeddings.embed_query(question), dtype=np.float32)
    cached_vecs = np.array([e["embedding"] for e in qa_cache], dtype=np.float32)
    norms = np.linalg.norm(cached_vecs, axis=1) * np.linalg.norm(q_vec) + 1e-9
    scores = cached_vecs @ q_vec / norms
    # Lấy thg mạnh nhất
    best_idx = int(np.argmax(scores))
    if scores[best_idx] >= threshold:
        print(f"💾 Cache hit (score={scores[best_idx]:.3f}): '{qa_cache[best_idx]['question']}'")
        return qa_cache[best_idx]["answer"]
    print("Thật đáng tiếc")
    return None

def add_to_cache(question: str, answer: str):
    embedding = embeddings.embed_query(question)
    qa_cache.append({
        "question": question,
        "answer": answer,
        "embedding": embedding
    })
    save_qa_cache(qa_cache)

def detect_lang(text: str) -> str:
    try:
        return detect(text)
    except LangDetectException:
        return "vi"
def translate_text(text: str, target_lang: str) -> str:
    # Không có nội dung
    if not text or not text.strip():
        return text

    # # Nếu đích là tiếng Việt thì khỏi dịch
    # if target_lang == "vi":
    #     print("✅ No translation needed (target is 'vi')")
    #     return text

    try:
        print(f"🔄 Translating answer to '{target_lang}'...")

        # Chia nhỏ text
        chunks = [text[i:i+4000] for i in range(0, len(text), 4000)]
        print(f"   ↳ Split into {len(chunks)} chunk(s)")

        translated = []

        # Mở client 1 lần
        with httpx.Client(
            verify=False,   # bypass SSL công ty
            timeout=20
        ) as client:

            for chunk in chunks:
                url = "https://translate.googleapis.com/translate_a/single"

                params = {
                    "client": "gtx",
                    "sl": "auto",
                    "tl": target_lang,
                    "dt": "t",
                    "q": chunk
                }

                response = client.get(url, params=params)
                response.raise_for_status()

                data = response.json()

                translated_text = "".join(
                    item[0] for item in data[0] if item and item[0]
                )

                translated.append(translated_text)

        print("✅ Translation done")
        return "\n".join(translated)

    except Exception as e:
        print(f"❌ Translation failed: {e} - returning original text")
        return text
# def translate_text(text: str, target_lang: str) -> str:
#     if target_lang == "vi":
#         print("✅ No translation needed (target is 'vi')")
#         return text
#     try:
#         print(f"🔄 Translating answer to '{target_lang}'...")
#         chunks = [text[i:i+4500] for i in range(0, len(text), 4500)]
#         print(f"   ↳ Split into {len(chunks)} chunk(s)")
#
#         translated = []
#         for chunk in chunks:
#             result = GoogleTranslator(source="vi", target=target_lang).translate(chunk)
#             translated.append(result)
#
#         print("✅ Translation done")
#         return "\n".join(translated)
#     except Exception as e:
#         print(f"❌ Translation failed: {e} - returning original text")
#         return text

def translate_text_with_aim(
    text: str,
    source_lang: str,
    target_lang: str
) -> str:
    """
    text        : nội dung cần dịch
    source_lang : ngôn ngữ đầu vào (vi, en, ja, zh, auto...)
    target_lang : ngôn ngữ đích
    """

    # Không có nội dung
    if not text or not text.strip():
        return text

    # Nếu cùng ngôn ngữ thì khỏi dịch
    if source_lang == target_lang:
        print("✅ Source and target are same language")
        return text

    try:
        print(
            f"🔄 Translating from '{source_lang}' to '{target_lang}'..."
        )

        # Chia nhỏ text
        chunks = [
            text[i:i+4000]
            for i in range(0, len(text), 4000)
        ]

        print(f"   ↳ Split into {len(chunks)} chunk(s)")

        translated = []

        # Mở client 1 lần
        with httpx.Client(
            verify=False,
            timeout=20
        ) as client:

            for chunk in chunks:
                url = "https://translate.googleapis.com/translate_a/single"

                params = {
                    "client": "gtx",
                    "sl": source_lang,   # ngôn ngữ đầu vào
                    "tl": target_lang,   # ngôn ngữ đích
                    "dt": "t",
                    "q": chunk
                }

                response = client.get(url, params=params)
                response.raise_for_status()

                data = response.json()

                translated_text = "".join(
                    item[0]
                    for item in data[0]
                    if item and item[0]
                )

                translated.append(translated_text)

        print("✅ Translation done")
        return "\n".join(translated)

    except Exception as e:
        print(
            f"❌ Translation failed: {e} - returning original text"
        )
        return text