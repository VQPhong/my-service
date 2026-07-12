from fastapi import APIRouter, HTTPException, Query

from shared.utils.blog_chatbot.rag.pipline import rag_answer
from shared.utils.blog_chatbot.rag.embeddings import AVAILABLE_SOURCES
from shared.utils.common.poppler_utils import validate_source
from shared.schemas.chatbot.chatbot_models import ChatAIRequest, ChatResponse
from shared.utils.blog_chatbot.rag.embeddings import db,get_all_sources


router = APIRouter(prefix="/chatbot", tags=["Chatbot"])


@router.post("/chatProcessing", response_model=ChatResponse)
def chat_once(payload: ChatAIRequest):
    message = payload.message.strip()
    source = payload.source.strip()

    if not message:
        return ChatResponse(
            answer="Vui lòng nhập câu hỏi"
        )

    if not source:
        return ChatResponse(
            answer="Vui lòng nhập tài liệu"
        )
    AVAILABLE_SOURCES2 = get_all_sources(db)
    detected_source = validate_source(source, AVAILABLE_SOURCES2)
    if not detected_source:
        return ChatResponse(
            answer=", ".join(get_all_sources(db))
        )

    answer = rag_answer(message, detected_source)

    return ChatResponse(
        answer=answer
    )