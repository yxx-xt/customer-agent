from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from app.agent.service import agent_service
from app.config import settings
from app.db.postgres import postgres_store
from app.schemas import (
    ChatRequest,
    ChatResponse,
    ClearRequest,
    HistoryResponse,
)

WEB_INDEX_FILE = Path(__file__).resolve().parents[1] / "web" / "index.html"


def verify_api_token(x_api_key: str | None = Header(default=None)) -> None:
    if settings.api_access_token and x_api_key != settings.api_access_token:
        raise HTTPException(status_code=401, detail="无效或缺失 X-API-Key")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.validate()
    postgres_store.init_tables()
    yield


app = FastAPI(
    title="星云智仓 CloudERP 智能客服 API",
    version="1.0.0",
    description="基于 LangChain + Milvus RAG + PostgreSQL 会话记忆的智能客服服务",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/", response_class=FileResponse)
def serve_index() -> FileResponse:
    if not WEB_INDEX_FILE.exists():
        raise HTTPException(status_code=404, detail="web/index.html 不存在")
    return FileResponse(WEB_INDEX_FILE)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post(
    "/api/chat",
    response_model=ChatResponse,
    dependencies=[Depends(verify_api_token)],
)
def chat_endpoint(req: ChatRequest) -> ChatResponse:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")
    try:
        result = agent_service.chat(question=question, thread_id=req.thread_id.strip())
        return ChatResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"对话处理失败: {exc}") from exc


@app.get(
    "/api/history/{thread_id}",
    response_model=HistoryResponse,
    dependencies=[Depends(verify_api_token)],
)
def history_endpoint(thread_id: str, limit: int = 50) -> HistoryResponse:
    try:
        rows = postgres_store.get_messages(thread_id=thread_id, limit=limit)
        serialized = []
        for row in rows:
            item = dict(row)
            if item.get("created_at") is not None:
                item["created_at"] = item["created_at"].isoformat()
            serialized.append(item)
        return HistoryResponse(thread_id=thread_id, messages=serialized)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"读取历史记录失败: {exc}") from exc


@app.post("/api/clear", dependencies=[Depends(verify_api_token)])
def clear_endpoint(req: ClearRequest) -> dict[str, str]:
    try:
        agent_service.clear_history(req.thread_id.strip())
        return {"status": "cleared", "thread_id": req.thread_id.strip()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"清空会话失败: {exc}") from exc