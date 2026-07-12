from langchain_ollama import ChatOllama
from shared.core.internal_chatbot.prompt import _REGEX_PROMPT
import re


_llm = ChatOllama(
    model="qwen2.5:14b-instruct",
    base_url="http://ollama:11434",
    temperature=0,
)

MAX_RETRY = 3


def generate_custom_regex(examples: list[str], errorCase: list[str], level: int) -> dict:
    if not examples:
        return {"ok": False, "regex": "", "error": "Cần ít nhất 1 ví dụ"}

    errorCase = errorCase or []

    regex_str = ""
    last_error = ""

    for attempt in range(MAX_RETRY):
        examples_str = "\n".join(f"- {e.strip()}" for e in examples)

        if errorCase:
            error_str = "\n".join(f"- {e.strip()}" for e in errorCase)
            error_section = f"Các dòng sau KHÔNG phải heading cùng cấp:\n{error_str}\n"
        else:
            error_section = ""

        prompt = _REGEX_PROMPT.format(
            level=level,
            examples=examples_str,
            error_section=error_section,
        )

        if last_error:
            prompt += f"\n\nLần trước bị lỗi: {last_error}\nHãy sửa lại."

        try:
            regex_str = _llm.invoke(prompt).content.strip()

            # 🔹 Clean output LLM
            regex_str = re.sub(r"^```[\w]*\n?|```$", "", regex_str).strip()
            regex_str = regex_str.strip("`").strip()
            regex_str = re.sub(r"^\(\?[a-z]+\)", "", regex_str).strip()

            pat = re.compile(regex_str, re.MULTILINE | re.IGNORECASE)

            failed = [ex.strip() for ex in examples if not pat.fullmatch(ex.strip())]

            wrong_match = [err.strip() for err in errorCase if pat.fullmatch(err.strip())]

            if not failed and not wrong_match:
                return {"ok": True, "regex": regex_str, "error": ""}

            if failed:
                last_error = f"Không match: {failed}"
            elif wrong_match:
                last_error = f"Match nhầm (cần loại): {wrong_match}"

        except re.error as e:
            last_error = f"Regex lỗi cú pháp: {e}"

    return {"ok": False, "regex": regex_str, "error": last_error}