from pydantic import BaseModel
from typing import List

class ChatRequest(BaseModel):
    query: str
    user_intent: str
    app_id: str


class ChatResponse(BaseModel):
    answer: str

class ChatAIRequest(BaseModel):
    source: str
    message: str
class ChatAIInternalRequest(BaseModel):
    query: str


class AddMarkdownRequest(BaseModel):
    content: str
    source: str


class AddDocxRequest(BaseModel):
    file_path: str


class DeleteSourceRequest(BaseModel):
    source: str

class ChatSourceResponse(BaseModel):
    answer: str
    sources: List[str] = []

class ChatLAIRequest(BaseModel):
    sources: List[str] = []
    message: str

class HeadingItem(BaseModel):
    id: str
    label: str
    example: str
    regex: str

class HeadingCatalogResponse(BaseModel):
    answer: str
    sources: dict[str, list[HeadingItem]]

class ResultRegexQuery(BaseModel):
    ok: bool
    regex: str
    error: str = ""  # ← optional, mặc định rỗng
class InputRegexQuery(BaseModel):
    examples: List[str] = []
    errors: List[str] = []
    level: int
class InputBuildPattern(BaseModel):
    h1Id: str | None = None
    h2Id: str | None = None
    h3Id: str | None = None
    h1CustomRegex: str | None = None
    h2CustomRegex: str | None = None
    h3CustomRegex: str | None = None

class PatternItem(BaseModel):
    level: int
    regex: str

class ResultBuildPattern(BaseModel):
    patterns: list[PatternItem]

class ResultPdfToMarkdown(BaseModel):
    source: int
    total: str
    content: str

class FileChunkResult(BaseModel):
    source: str
    content: str

class AddVectorResponse(BaseModel):
    success: bool
    files: list[FileChunkResult]

class TranslateAnswer(BaseModel):
    text: str
    source_language: str
    target_language: str

