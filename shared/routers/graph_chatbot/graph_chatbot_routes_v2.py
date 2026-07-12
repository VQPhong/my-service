from fastapi import APIRouter, HTTPException
from shared.schemas.chatbot.chatbot_models import ChatRequest, ChatResponse
from shared.services.graph_chatbot.chatbot_service import ChatbotService

router = APIRouter(tags=["chatbot"])

chatbot_service = ChatbotService()


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    try:

        answer = chatbot_service.ask(
            query=request.query,
            user_intent=request.user_intent,
            app_id=request.app_id
        )

        return ChatResponse(answer=answer)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))