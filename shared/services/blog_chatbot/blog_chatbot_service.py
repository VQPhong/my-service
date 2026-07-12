import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import Docx2txtLoader

from langchain_core.documents import Document
from shared.core.Config import FAISS_INDEX_PATH
from shared.utils.common.poppler_utils import is_heading_md,is_heading





def add_context_markdown(db, content, source):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=120,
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

    current_heading = None
    final_chunks = []

    for i, chunk in enumerate(chunks):
        text = chunk.page_content.strip()
        lines = text.splitlines()

        if lines and is_heading_md(lines[0]):
            current_heading = lines[0].strip()

        if current_heading and not is_heading_md(lines[0]):
            chunk.page_content = f"{current_heading}\n{text}"

        meta = {
            "source": source,
            "chunk_id": i,
            "heading": current_heading,
            "content_type": "text",
            "language": "vi"
        }
        chunk.metadata.update(meta)
        final_chunks.append(chunk)

    before = db.index.ntotal
    db.add_documents(final_chunks)
    after = db.index.ntotal
    db.save_local(FAISS_INDEX_PATH)
    print(f"✅ Ingest {len(final_chunks)} chunks từ {source}")
    print(f"📊 Vector count: {before} → {after}")

def add_file_to_faiss(db, file_path):
    filename = os.path.basename(file_path)

    loader = Docx2txtLoader(file_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=120,
        separators=[
            "\n## ", "\n### ",  # heading
            "\n\n", "\n",
            ". ", "! ", "? "
        ],
    )

    chunks = splitter.split_documents(documents)

    current_heading = None
    final_chunks = []
    for i, chunk in enumerate(chunks):
        text = chunk.page_content.strip()
        lines = text.splitlines()

        # nếu dòng đầu là heading → cập nhật heading hiện tại
        if lines and is_heading(lines[0]):
            current_heading = lines[0].strip()

        # nếu có heading cha → prefix vào content
        if current_heading and not is_heading(lines[0]):
            chunk.page_content = f"{current_heading}\n{text}"

        # source_file = os.path.basename(chunk.metadata.get("source", ""))

        chunk.metadata.update({
            "source": filename,
            "chunk_id": i,
            "heading": current_heading,
            "content_type": "text",
            "language": "vi"
        })

        final_chunks.append(chunk)


    before = db.index.ntotal
    db.add_documents(final_chunks)
    after = db.index.ntotal

    db.save_local(FAISS_INDEX_PATH)

    print(f"✅ Đã thêm {len(chunks)} chunks từ {filename}")
    print(f"📊 Vector count: {before} → {after}")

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