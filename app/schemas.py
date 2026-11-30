from typing import Any
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="用户当前输入的问题")
    thread_id: str = Field(default="default_user", min_length=1, description="会话 ID")


class SourceItem(BaseModel):
    chunk_id: Any = None
    type: str | None = None
    score: float = 0.0
    source: str | None = None
    snippet: str = ""


class ChatResponse(BaseModel):
    thread_id: str
    reply: str
    rewritten_question: str | None = None
    sources: list[SourceItem] = Field(default_factory=list)


class ClearRequest(BaseModel):
    thread_id: str = Field(default="default_user", min_length=1, description="要清空的会话 ID")


class HistoryResponse(BaseModel):
    thread_id: str
    messages: list[dict[str, Any]] = Field(default_factory=list)