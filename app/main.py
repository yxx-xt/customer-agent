import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import AsyncIterator
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from app.agent.service import agent_service
from app.config import settings
from app.db.postgres import postgres_store
from app.rag.retriever import rag_retriever
from app.schemas import (
    ChatRequest,
    ChatResponse,
    ClearRequest,
    HistoryResponse,
    SessionCreateRequest,
    SessionItem,
    SessionListResponse,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
WEB_INDEX_FILE = PROJECT_DIR / "web" / "index.html"
WEB_DB_FILE = PROJECT_DIR / "web" / "db.html"


def verify_api_token(x_api_key: str | None = Header(default=None)) -> None:
    if settings.api_access_token and x_api_key != settings.api_access_token:
        raise HTTPException(status_code=401, detail="无效或缺失 X-API-Key")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.validate()
    await asyncio.to_thread(postgres_store.init_tables)
    # 预热 Milvus gRPC 连接与数据库上下文
    await asyncio.to_thread(lambda: rag_retriever.client.has_collection(settings.milvus_collection_name))
    try:
        yield
    finally:
        await asyncio.to_thread(postgres_store.close_pool)


app = FastAPI(
    title="星云智仓 CloudERP 智能客服 API",
    version="1.0.0",
    description="基于 LangChain + Milvus RAG + PostgreSQL 会话记忆的异步流式智能客服服务",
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
async def serve_index() -> FileResponse:
    if not WEB_INDEX_FILE.exists():
        raise HTTPException(status_code=404, detail="web/index.html 不存在")
    return FileResponse(WEB_INDEX_FILE)


@app.get("/db", response_class=FileResponse)
async def serve_db_viewer() -> FileResponse:
    if not WEB_DB_FILE.exists():
        raise HTTPException(status_code=404, detail="web/db.html 不存在")
    return FileResponse(WEB_DB_FILE)


@app.get("/health")
async def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get(
    "/api/sessions",
    response_model=SessionListResponse,
    dependencies=[Depends(verify_api_token)],
)
async def list_sessions_endpoint(limit: int = 50) -> SessionListResponse:
    try:
        rows = await asyncio.to_thread(postgres_store.list_sessions, limit=limit)
        items = [
            SessionItem(
                thread_id=row["thread_id"],
                status=row.get("status", "active"),
                message_count=int(row.get("message_count", 0)),
                updated_at=row["updated_at"].isoformat() if row.get("updated_at") else None,
            )
            for row in rows
        ]
        return SessionListResponse(sessions=items)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"读取会话列表失败: {exc}") from exc


@app.post(
    "/api/sessions",
    response_model=SessionItem,
    dependencies=[Depends(verify_api_token)],
)
async def create_session_endpoint(req: SessionCreateRequest) -> SessionItem:
    tid = req.thread_id.strip()
    if not tid:
        raise HTTPException(status_code=400, detail="会话 ID 不能为空")
    try:
        await asyncio.to_thread(postgres_store.ensure_session, tid)
        return SessionItem(thread_id=tid, status="active", message_count=0)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"创建会话失败: {exc}") from exc


@app.delete(
    "/api/sessions/{thread_id}",
    dependencies=[Depends(verify_api_token)],
)
async def delete_session_endpoint(thread_id: str) -> dict[str, str]:
    try:
        deleted = await asyncio.to_thread(postgres_store.delete_session, thread_id.strip())
        if not deleted:
            raise HTTPException(status_code=404, detail="会话不存在")
        return {"status": "deleted", "thread_id": thread_id.strip()}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"删除会话失败: {exc}") from exc


@app.get(
    "/api/db/postgres",
    dependencies=[Depends(verify_api_token)],
)
async def inspect_postgres_endpoint(
    thread_id: str | None = None, limit: int = 100
) -> dict:
    try:
        clean_tid = thread_id.strip() if thread_id else None
        return await asyncio.to_thread(
            postgres_store.inspect_database, thread_id=clean_tid, message_limit=limit
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"读取 PostgreSQL 失败: {exc}") from exc


@app.get(
    "/api/db/milvus",
    dependencies=[Depends(verify_api_token)],
)
async def inspect_milvus_endpoint(limit: int = 200) -> dict:
    try:
        return await asyncio.to_thread(rag_retriever.inspect_collection, limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"读取 Milvus 失败: {exc}") from exc


@app.get(
    "/api/db/milvus/search",
    dependencies=[Depends(verify_api_token)],
)
async def search_milvus_debug_endpoint(q: str, k: int = 5) -> dict:
    query = q.strip()
    if not query:
        raise HTTPException(status_code=400, detail="测试查询不能为空")
    try:
        hits = await asyncio.to_thread(rag_retriever.retrieve, query, k)
        return {
            "query": query,
            "score_threshold": settings.score_threshold,
            "metrics": rag_retriever.get_last_metrics(),
            "hits": hits,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Milvus 检索测试失败: {exc}") from exc


@app.post(
    "/api/chat",
    response_model=ChatResponse,
    dependencies=[Depends(verify_api_token)],
)
async def chat_endpoint(req: ChatRequest) -> ChatResponse:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")
    try:
        result = await agent_service.achat(question=question, thread_id=req.thread_id.strip())
        return ChatResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"对话处理失败: {exc}") from exc


@app.post(
    "/api/chat/stream",
    dependencies=[Depends(verify_api_token)],
)
async def chat_stream_endpoint(req: ChatRequest) -> StreamingResponse:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")
    thread_id = req.thread_id.strip()

    async def event_generator() -> AsyncIterator[str]:
        try:
            async for evt in agent_service.astream_chat(question=question, thread_id=thread_id):
                event_name = evt["event"]
                payload = json.dumps(evt["data"], ensure_ascii=False)
                yield f"event: {event_name}\ndata: {payload}\n\n"
        except asyncio.CancelledError:
            return
        except Exception as exc:
            err_payload = json.dumps({"detail": f"对话处理失败: {exc}"}, ensure_ascii=False)
            yield f"event: error\ndata: {err_payload}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get(
    "/api/history/{thread_id}",
    response_model=HistoryResponse,
    dependencies=[Depends(verify_api_token)],
)
async def history_endpoint(thread_id: str, limit: int = 50) -> HistoryResponse:
    try:
        rows = await asyncio.to_thread(
            postgres_store.get_messages, thread_id=thread_id, limit=limit
        )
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
async def clear_endpoint(req: ClearRequest) -> dict[str, str]:
    try:
        tid = req.thread_id.strip()
        await agent_service.aclear_history(tid)
        return {"status": "cleared", "thread_id": tid}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"清空会话失败: {exc}") from exc