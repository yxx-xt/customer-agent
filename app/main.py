import asyncio, json
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from app.agent.service import agent_service
from app.config import settings
from app.db.postgres import postgres_store
from app.rag.retriever import rag_retriever
from app.schemas import ChatRequest, ChatResponse, ClearRequest, HistoryResponse, SessionCreateRequest, SessionItem, SessionListResponse

WEB_DIR = Path(__file__).resolve().parents[1] / "web"
async def run(func, *args, **kwargs): return await asyncio.to_thread(func, *args, **kwargs)

def verify_token(x_api_key: str | None = Header(None)):
    if settings.api_access_token and x_api_key != settings.api_access_token:
        raise HTTPException(401, "无效或缺失 X-API-Key")
auth = [Depends(verify_token)]

@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.validate()
    await run(postgres_store.init_tables)
    await run(lambda: rag_retriever.client.has_collection(settings.milvus_collection_name))
    yield
    await run(postgres_store.close_pool)

app = FastAPI(title="CloudERP API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

@app.exception_handler(Exception)
async def global_exc_handler(req: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"detail": f"服务器内部错误: {exc}"})

@app.get("/")
async def serve_index(): return FileResponse(WEB_DIR / "index.html")

@app.get("/db")
async def serve_db(): return FileResponse(WEB_DIR / "db.html")

@app.get("/health")
async def health(): return {"status": "ok"}

@app.get("/api/sessions", response_model=SessionListResponse, dependencies=auth)
async def list_sessions(limit: int = 50):
    rows = await run(postgres_store.list_sessions, limit=limit)
    return {"sessions": [{"thread_id": r["thread_id"], "status": r.get("status", "active"), "message_count": int(r.get("message_count", 0)), "updated_at": r["updated_at"].isoformat() if r.get("updated_at") else None} for r in rows]}

@app.post("/api/sessions", response_model=SessionItem, dependencies=auth)
async def create_session(req: SessionCreateRequest):
    if not req.thread_id.strip(): raise HTTPException(400, "会话 ID 不能为空")
    await run(postgres_store.ensure_session, req.thread_id.strip())
    return {"thread_id": req.thread_id.strip(), "status": "active", "message_count": 0}

@app.delete("/api/sessions/{thread_id}", dependencies=auth)
async def del_session(thread_id: str):
    if not await run(postgres_store.delete_session, thread_id.strip()): raise HTTPException(404, "会话不存在")
    return {"status": "deleted", "thread_id": thread_id.strip()}

@app.get("/api/db/postgres", dependencies=auth)
async def inspect_pg(thread_id: str = None, limit: int = 100):
    return await run(postgres_store.inspect_database, thread_id=thread_id.strip() if thread_id else None, message_limit=limit)

@app.get("/api/db/milvus", dependencies=auth)
async def inspect_milvus(limit: int = 200):
    return await run(rag_retriever.inspect_collection, limit=limit)

@app.get("/api/db/milvus/search", dependencies=auth)
async def search_milvus(q: str, k: int = 5):
    if not q.strip(): raise HTTPException(400, "查询不能为空")
    return {"query": q.strip(), "score_threshold": settings.score_threshold, "metrics": rag_retriever.get_last_metrics(), "hits": await run(rag_retriever.retrieve, q.strip(), k)}

@app.post("/api/chat", response_model=ChatResponse, dependencies=auth)
async def chat(req: ChatRequest):
    if not req.question.strip(): raise HTTPException(400, "问题不能为空")
    return await agent_service.achat(question=req.question.strip(), thread_id=req.thread_id.strip())

@app.post("/api/chat/stream", dependencies=auth)
async def chat_stream(req: ChatRequest):
    if not req.question.strip(): raise HTTPException(400, "问题不能为空")
    async def gen():
        try:
            async for evt in agent_service.astream_chat(question=req.question.strip(), thread_id=req.thread_id.strip()):
                yield f"event: {evt['event']}\ndata: {json.dumps(evt['data'], ensure_ascii=False)}\n\n"
        except asyncio.CancelledError: return
        except Exception as e: yield f"event: error\ndata: {json.dumps({'detail': str(e)}, ensure_ascii=False)}\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"})

@app.get("/api/history/{thread_id}", response_model=HistoryResponse, dependencies=auth)
async def history(thread_id: str, limit: int = 50):
    rows = await run(postgres_store.get_messages, thread_id=thread_id, limit=limit)
    return {"thread_id": thread_id, "messages": [{**dict(r), "created_at": r["created_at"].isoformat() if r.get("created_at") else None} for r in rows]}

@app.post("/api/clear", dependencies=auth)
async def clear(req: ClearRequest):
    await agent_service.aclear_history(req.thread_id.strip())
    return {"status": "cleared", "thread_id": req.thread_id.strip()}