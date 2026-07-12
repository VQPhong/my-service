import os
from shared.services.blog_chatbot.blog_chatbot_service import add_context_markdown,add_file_to_faiss,delete_by_source
from shared.utils.blog_chatbot.rag.embeddings import db
from fastapi import APIRouter, HTTPException
from shared.schemas.chatbot.chatbot_models  import (
    AddMarkdownRequest,
    AddDocxRequest,
    DeleteSourceRequest,
    ChatResponse
)
router = APIRouter(prefix="/updateAI", tags=["Data Export"])
@router.post("/addMarkdown", response_model=ChatResponse)
def add_markdown(payload: AddMarkdownRequest):
    content = payload.content.strip()
    source = payload.source.strip()


    if not content:
        raise HTTPException(400, "Content rỗng")

    if not source:
        raise HTTPException(400, "Source rỗng")

    add_context_markdown(db, content, source)

    return ChatResponse(
        answer="OK"
    )

@router.post("/addDocx",response_model=ChatResponse)
def add_docx(payload: AddDocxRequest):
    file_path = payload.file_path.strip()

    if not os.path.exists(file_path):
        raise HTTPException(404, "Không tìm thấy file")

    add_file_to_faiss(db, file_path)

    return ChatResponse(
        answer="OK"
    )
@router.post("/deleteSource",response_model=ChatResponse)
def delete_source(payload: DeleteSourceRequest):
    source = payload.source.strip()

    if not source:
        raise HTTPException(400, "Source rỗng")

    delete_by_source(db, source)

    return ChatResponse(
        answer="OK"
    )

