from typing import Any
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="用户当前输入的问题")
    thread_id: str = Field(
        default="default_user", min_length=1, max_length=128, description="会话 ID"
    )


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
    thread_id: str = Field(
        default="default_user", min_length=1, max_length=128, description="要清空的会话 ID"
    )


class SessionCreateRequest(BaseModel):
    thread_id: str = Field(..., min_length=1, max_length=128, description="要创建或激活的会话 ID")


class SessionItem(BaseModel):
    thread_id: str
    status: str = "active"
    message_count: int = 0
    updated_at: str | None = None


class SessionListResponse(BaseModel):
    sessions: list[SessionItem] = Field(default_factory=list)


class HistoryResponse(BaseModel):
    thread_id: str
    messages: list[dict[str, Any]] = Field(default_factory=list)