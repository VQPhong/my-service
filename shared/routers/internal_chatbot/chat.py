from fastapi import APIRouter, HTTPException, Query, UploadFile,Form,File
from shared.schemas.chatbot.chatbot_models import *
from shared.utils.internal_chatbot.embeddings import get_all_sources,db
from shared.utils.internal_chatbot.pipline import rag_answer,summarize_all_files, translate_text_with_aim
from shared.core.internal_chatbot.pattern_heading import H1_CATALOG,H2_CATALOG,H3_CATALOG,pattern_to_dict,PRESETS,build_pattern_list
from shared.core.internal_chatbot.regex_headings import generate_custom_regex
from shared.services.internal_chatbot.crud_servie import add_to_vectordb, delete_by_source,add_vector_text_db
from langchain_ollama import OllamaEmbeddings, ChatOllama
from shared.core.internal_chatbot.config import *
from langchain_community.vectorstores import FAISS



from typing import List
import os
import tempfile


router = APIRouter(prefix="/chatbotInternal", tags=["ChatbotInternal"])

@router.post("/chatProcessing", response_model=ChatResponse)
def chat_once(payload: ChatLAIRequest):
    message = payload.message.strip()
    sources = [s.strip() for s in payload.sources if s.strip()]

    if not message:
        return ChatResponse(
            answer="Vui lòng nhập câu hỏi"
        )

    all_summarize = summarize_all_files()

    # truyền list sources vào
    answer = rag_answer(message, sources)

    return ChatResponse(
        answer=answer
    )


@router.post("/sendSources", response_model=ChatSourceResponse)
def get_sources():
    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL,  # ⚠️ có thể đổi sau
        base_url=OLLAMA_BASE_URL
    )

    db1 = FAISS.load_local(
        FAISS_INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    available_sources = list(get_all_sources(db1))

    return ChatSourceResponse(
        answer="OK",
        sources=available_sources
    )

@router.post("/sendHeadingCatalog", response_model=HeadingCatalogResponse)
def get_heading_catalog():
    return {
        "answer": "OK",
        "sources": {
            "h1": [pattern_to_dict(p) for p in H1_CATALOG.values()],
            "h2": [pattern_to_dict(p) for p in H2_CATALOG.values()],
            "h3": [pattern_to_dict(p) for p in H3_CATALOG.values()],
        }
    }

@router.post("/sendRegexQuery", response_model=ResultRegexQuery)
def get_regex_query(payload: InputRegexQuery):
    result = generate_custom_regex(payload.examples,payload.errors , payload.level)
    return ResultRegexQuery(
        ok=result["ok"],
        regex=result["regex"],
        error=result["error"]
    )
@router.post("/buildPatternList", response_model=ResultBuildPattern)
def add_vector_db(payload: InputBuildPattern):
    patterns = build_pattern_list(
        h1_id=payload.h1_id,
        h2_id=payload.h2_id,
        h3_id=payload.h3_id,
        h1_custom_regex=payload.h1_custom_regex,
        h2_custom_regex=payload.h2_custom_regex,
        h3_custom_regex=payload.h3_custom_regex,
    )
    return ResultBuildPattern(
        patterns=[PatternItem(level=lv, regex=pat.pattern) for lv, pat in patterns],
    )
@router.post("/add-vector/from-upload", response_model=AddVectorResponse)
async def add_from_upload(
    files: List[UploadFile] = File(...),
    payload: str = Form(...),
):
    input_data = InputBuildPattern.model_validate_json(payload)

    tmp_paths = []
    original_names = []

    try:
        for file in files:
            contents = await file.read()

            original_names.append(file.filename)

            # 🔥 FIX: lấy đúng extension
            ext = os.path.splitext(file.filename)[1].lower()



            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(contents)
                tmp_paths.append(tmp.name)

        patterns = build_pattern_list(
            h1_id=input_data.h1Id,
            h2_id=input_data.h2Id,
            h3_id=input_data.h3Id,
            h1_custom_regex=input_data.h1CustomRegex,
            h2_custom_regex=input_data.h2CustomRegex,
            h3_custom_regex=input_data.h3CustomRegex,
        )
        print("Patterns: ",patterns)

        result = add_to_vectordb(
            patterns=patterns,
            pdf_paths=tmp_paths,
            original_names=original_names,
        )

    finally:
        for p in tmp_paths:
            try:
                os.remove(p)
            except:
                pass

    return AddVectorResponse(
        success=True,
        files=[FileChunkResult(**item) for item in result]
    )
@router.post("/deleteSource",response_model=ChatResponse)
def delete_source(payload: DeleteSourceRequest):
    source = payload.source.strip()

    if not source:
        raise HTTPException(400, "Source rỗng")
    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL
    )

    db = FAISS.load_local(
        FAISS_INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True,
    )

    delete_by_source(db, source)

    return ChatResponse(
        answer="OK"
    )
@router.post("/add-markdown", response_model=ChatResponse)
def add_markdown(payload: AddMarkdownRequest):
    content = payload.content.strip()
    source = payload.source.strip()


    if not content:
        raise HTTPException(400, "Content rỗng")

    if not source:
        raise HTTPException(400, "Source rỗng")

    add_vector_text_db(content, source)

    return ChatResponse(
        answer="OK"
    )

@router.post("/translate", response_model=ChatResponse)
def translate(payload: TranslateAnswer):
    text = payload.text
    source_language = payload.source_language
    target_language = payload.target_language

    if not text or not text.strip():
        return ChatResponse(
            answer="Vui lòng nhập nội dung cần dịch"
        )

    answer = translate_text_with_aim(
        text=text,
        source_lang=source_language,
        target_lang=target_language
    )

    return ChatResponse(
        answer=answer
    )


