from fastapi import FastAPI

from shared.routers.internal_chatbot.chat import router as chat_router

app = FastAPI()


app.include_router(chat_router)

