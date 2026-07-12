from fastapi import APIRouter, HTTPException
from shared.schemas.chatbot.chatbot_models import ChatRequest, ChatResponse

from neo4j_graphrag.embeddings import OllamaEmbeddings
from neo4j_graphrag.llm import OllamaLLM

from shared.core.setting import INDEX_NAME
from shared.manager.neo4j.neo4j_manager import neo4j_manager

import logging

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chatbot"])

embedder = OllamaEmbeddings(model="nomic-embed-text")

llm = OllamaLLM(
    model_name="llama3.1",
    model_params={
        "temperature": 0,
        "num_predict": 2000,
    }
)


# ===== Cypher retrieval =====

def retrieve_steps(tx, embedding):
    query = """
    CALL db.index.vector.queryNodes($index_name, 5, $embedding)
    YIELD node, score

    OPTIONAL MATCH (node)-[:NEXT]->(next)

    RETURN node.id AS step_name,
           node.content AS text,
           node.order AS step_order,
           next.id AS next_step,
           next.content AS next_text,
           score
    ORDER BY step_order
    """

    return list(tx.run(query, index_name=INDEX_NAME, embedding=embedding))


def build_context(records):

    context_lines = []

    for r in records:
        if r["text"]:
            context_lines.append(
                f"Bước {r['step_order']}: {r['text']}"
            )

    return "\n".join(context_lines)


# ===== Endpoint =====

@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    try:
        driver = neo4j_manager.get_driver("default")

        # ===== Step 1 - embedding =====
        query_embedding = embedder.embed_query(request.query)

        # ===== Step 2 - retrieval =====
        with driver.session() as session:
            records = session.execute_read(retrieve_steps, query_embedding)

        # ===== Debug log =====
        logger.info("Retrieved records:")
        for r in records:
            logger.info(dict(r))

        context = build_context(records)

        logger.info("Context built:\n%s", context)

        # ===== Step 3 - prompt =====
        prompt = f"""
Bạn là trợ lý hướng dẫn sử dụng hệ thống.

Context:
{context}

Câu hỏi:
{request.query}

Nếu câu hỏi liên quan quy trình, hãy liệt kê theo thứ tự.
"""

        # ===== Step 4 - LLM =====
        llm_response = llm.invoke(prompt)

        return ChatResponse(answer=llm_response.content)

    except Exception as e:
        logger.exception("Chatbot error")
        raise HTTPException(status_code=500, detail=str(e))