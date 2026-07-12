"""Migration 003 - thêm skill submit_survey_proposal vào qi_skills.

Skill này cho phép SkillAgent gọi POST /survey/submit để lưu đề xuất phần mềm
đã hoàn chỉnh vào hệ thống (Qdrant + FalkorDB).
"""
import sys
import os

from ollama import Client as OllamaClient
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from uuid import uuid5, NAMESPACE_DNS

_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _root not in sys.path:
    sys.path.insert(0, _root)

_SKILL = {
    "name":        "submit_survey_proposal",
    "description": (
        "Gửi đề xuất phần mềm đã hoàn chỉnh lên hệ thống. "
        "Dùng khi người dùng đã cung cấp đầy đủ 6 trường: "
        "tiêu đề (title), mục tiêu (goal), quy trình hiện tại (current_process), "
        "quy trình mong đợi (expected_process), phòng ban (department), "
        "mức độ ưu tiên (priority)."
    ),
    "permission":  "internal",
    "api_url":     "http://localhost:8002/survey/submit",
    "http_method": "POST",
    "payload_schema": {
        "type": "object",
        "properties": {
            "username": {
                "type":        "string",
                "description": "Tên đăng nhập của người gửi đề xuất",
            },
            "draft": {
                "type":        "object",
                "description": "Thông tin đề xuất phần mềm đầy đủ",
                "properties": {
                    "title":            {"type": "string", "description": "Tiêu đề ngắn gọn"},
                    "goal":             {"type": "string", "description": "Mục tiêu cụ thể, đo lường được"},
                    "current_process":  {"type": "string", "description": "Vấn đề / quy trình hiện tại"},
                    "expected_process": {"type": "string", "description": "Giải pháp / quy trình mong đợi"},
                    "department":       {"type": "string", "description": "Tên hoặc mã phòng ban"},
                    "priority":         {
                        "type":        "string",
                        "enum":        ["Gấp", "Bình thường", "Thấp"],
                        "description": "Mức độ ưu tiên",
                    },
                },
                "required": ["title", "goal", "current_process", "expected_process", "department", "priority"],
            },
        },
        "required": ["username", "draft"],
    },
    "response_description": (
        "Trả về kết quả upsert proposal vào Qdrant kèm falkor_written (bool). "
        "Nếu thành công, proposal được lưu và có thể tra cứu qua search."
    ),
    "example_prompts": [
        "Gửi đề xuất phần mềm quản lý kho hàng",
        "Submit proposal hệ thống chấm công tự động",
        "Lưu yêu cầu phần mềm của phòng kế toán vào hệ thống",
        "Hoàn thành và gửi đề xuất phần mềm",
    ],
    "is_active": True,
}


def _embed_skill(ollama: OllamaClient, embed_model: str, skill: dict) -> list[float]:
    parts = [skill["name"], skill["description"]] + skill["example_prompts"]
    text  = "\n".join(parts)
    resp  = ollama.embed(model=embed_model, input=text)
    return resp.embeddings[0]


def run(params: dict) -> None:
    client      = QdrantClient(url=params["url"], api_key=params.get("api_key"))
    ollama      = OllamaClient(host=params["ollama_url"])
    embed_model = params["embed_model"]
    collection  = "qi_skills"

    existing_collections = {c.name for c in client.get_collections().collections}
    if collection not in existing_collections:
        print(f"  LỖI: collection '{collection}' chưa tồn tại - chạy migration 001 trước.")
        return

    skill_id = str(uuid5(NAMESPACE_DNS, f"skill:{_SKILL['name']}"))
    print(f"  Embedding skill '{_SKILL['name']}'...")
    vector = _embed_skill(ollama, embed_model, _SKILL)

    point = PointStruct(
        id     = skill_id,
        vector = vector,
        payload = {
            "name":                 _SKILL["name"],
            "description":          _SKILL["description"],
            "permission":           _SKILL["permission"],
            "api_url":              _SKILL["api_url"],
            "http_method":          _SKILL["http_method"],
            "payload_schema":       _SKILL["payload_schema"],
            "response_description": _SKILL["response_description"],
            "example_prompts":      _SKILL["example_prompts"],
            "is_active":            _SKILL["is_active"],
        },
    )
    client.upsert(collection_name=collection, points=[point])
    print(f"  Upserted skill '{_SKILL['name']}' (id={skill_id}) vào '{collection}'")
    print("Migration 003 hoàn thành.")
