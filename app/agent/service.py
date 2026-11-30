import asyncio
import os
import re
import time
from typing import Any, AsyncIterator
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from app.agent.info_agent import info_agent
from app.agent.middleware import (
    ChatContext,
    GuardrailMiddleware,
    InputSanitizeMiddleware,
    MiddlewarePipeline,
    OutputPolishMiddleware,
    RateLimitMiddleware,
    TimingAndAuditMiddleware,
)
from app.agent.prompts import (
    CUSTOMER_SERVICE_SYSTEM_PROMPT,
    build_rewrite_prompt,
)
from app.config import settings
from app.db.postgres import postgres_store
from app.rag.retriever import rag_retriever

HISTORY_KEYWORDS = [
    "前面问了",
    "之前问了",
    "我问过什么",
    "问了什么问题",
    "历史问题",
    "刚才问了",
    "上一句",
    "上一个问题",
    "我都问了什么",
    "对话记录",
    "聊天记录",
    "问过哪些",
]

COREFERENCE_PATTERN = re.compile(
    r"(它们|它|这个|那个|这些|那些|该版本|该套餐|这款|此版本|前者|后者|两者|二者|"
    r"刚才|刚刚|上面|前面|之前|上文|提到的|说的|讲的)"
)

FOLLOWUP_PREFIX_PATTERN = re.compile(
    r"^(那|那么|还有|另外|如果|要是|升级|续费|增购|怎么卖|多少钱|支持吗|可以吗|能吗)"
)

EXPLICIT_ENTITY_KEYWORDS = ("试用版", "基础版", "专业版", "企业版", "星云智仓")


def _extract_chunk_text(chunk: Any) -> str:
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "".join(parts)
    return str(content or "")


class CustomerAgentService:
    def __init__(self) -> None:
        self._llm: ChatOpenAI | None = None
        self.enable_rewrite: bool = (
            os.getenv("ENABLE_QUESTION_REWRITE", "true").strip().lower()
            not in ("0", "false", "no", "off")
        )
        self.pipeline = MiddlewarePipeline(
            [
                RateLimitMiddleware(
                    max_requests=settings.rate_limit_per_minute,
                    window_seconds=60,
                ),
                InputSanitizeMiddleware(max_len=500),
                GuardrailMiddleware(),
                TimingAndAuditMiddleware(),
                OutputPolishMiddleware(),
            ]
        )

    @property
    def llm(self) -> ChatOpenAI:
        if self._llm is None:
            self._llm = ChatOpenAI(
                model=settings.llm_model,
                api_key=settings.zhipuai_api_key,
                base_url=settings.zhipuai_base_url,
                temperature=0,
                timeout=30,
                max_retries=1,
                reasoning_effort="low",
            )
        return self._llm

    @staticmethod
    def is_history_question(question: str) -> bool:
        return any(kw in question for kw in HISTORY_KEYWORDS)

    def _build_history_answer(self, messages: list[dict[str, Any]]) -> str:
        user_questions = [
            f"{idx}. {msg['content']}"
            for idx, msg in enumerate((m for m in messages if m.get("role") == "user"), 1)
        ]
        if not user_questions:
            return "我们还没有开始对话，您还没有问过问题。"
        return "您在本次对话中问过以下问题：\n" + "\n".join(user_questions)

    def needs_rewrite(self, question: str, messages: list[dict[str, Any]]) -> bool:
        if not self.enable_rewrite:
            return False

        recent = [m for m in messages if m.get("role") in ("user", "assistant")][-6:]
        if not recent:
            return False

        q = question.strip()
        if COREFERENCE_PATTERN.search(q):
            return True

        if len(q) <= 16 and FOLLOWUP_PREFIX_PATTERN.search(q):
            if not any(ent in q for ent in EXPLICIT_ENTITY_KEYWORDS):
                return True

        return False

    @staticmethod
    def _build_history_text(messages: list[dict[str, Any]]) -> str:
        recent = [m for m in messages if m.get("role") in ("user", "assistant")][-6:]
        history_lines = []
        for msg in recent:
            role_cn = "用户" if msg.get("role") == "user" else "客服"
            history_lines.append(f"{role_cn}：{msg.get('content', '')}")
        return "\n".join(history_lines)

    @staticmethod
    def _clean_rewritten_text(raw: str, fallback: str) -> tuple[str, bool]:
        rewritten = (raw or "").strip()
        for prefix in ["改写后的问题：", "改写后的问题:", "问题：", "问题:"]:
            if rewritten.startswith(prefix):
                rewritten = rewritten[len(prefix) :].strip()
        final_q = rewritten or fallback
        return final_q, final_q != fallback

    async def arewrite_question(
        self, question: str, messages: list[dict[str, Any]]
    ) -> tuple[str, bool]:
        if not self.needs_rewrite(question, messages):
            return question, False
        history_text = self._build_history_text(messages)
        resp = await self.llm.ainvoke(build_rewrite_prompt(question, history_text))
        return self._clean_rewritten_text(_extract_chunk_text(resp), question)

    @staticmethod
    def _log_latency(ctx: ChatContext, timings: dict[str, Any]) -> None:
        ctx.meta["timings"] = timings
        total = timings.get("total_ms", 0.0)
        ttft = timings.get("ttft_ms", total)
        cache_tag = "HIT" if timings.get("embed_cache_hit") else "MISS"
        print(
            f"[Latency] thread={ctx.thread_id} | route={ctx.route} | "
            f"TTFT={ttft}ms | total={total}ms\n"
            f"  ├─ PG读取: {timings.get('pg_read_ms', 0.0)}ms\n"
            f"  ├─ 意图改写: {timings.get('rewrite_ms', 0.0)}ms (triggered={timings.get('rewritten', False)})\n"
            f"  ├─ 向量检索: {timings.get('retrieve_ms', 0.0)}ms "
            f"(Embedding: {timings.get('embed_ms', 0.0)}ms [cache={cache_tag}] | Milvus: {timings.get('milvus_ms', 0.0)}ms)\n"
            f"  ├─ 主模型生成: {timings.get('llm_ms', 0.0)}ms (model={settings.llm_model})\n"
            f"  └─ PG写入: {timings.get('pg_write_ms', 0.0)}ms"
        )

    @staticmethod
    def _load_session_history(thread_id: str) -> list[dict[str, Any]]:
        postgres_store.ensure_session(thread_id)
        return postgres_store.get_messages(thread_id, limit=50)

    @staticmethod
    def _save_turn_messages(
        thread_id: str,
        user_question: str,
        assistant_reply: str,
        rewritten_question: str | None,
        metadata: dict[str, Any],
    ) -> None:
        postgres_store.add_message(
            thread_id,
            "user",
            user_question,
            rewritten_question=rewritten_question,
        )
        postgres_store.add_message(
            thread_id,
            "assistant",
            assistant_reply,
            rewritten_question=rewritten_question,
            metadata=metadata,
        )

    async def astream_chat(
        self, question: str, thread_id: str = "default_user"
    ) -> AsyncIterator[dict[str, Any]]:
        """异步流式对话生成器，依次产出 meta / delta / done（或 error）事件。"""
        t_start = time.perf_counter()
        timings: dict[str, Any] = {}
        first_token_recorded = False

        def mark_first_token() -> None:
            nonlocal first_token_recorded
            if not first_token_recorded:
                timings["ttft_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
                first_token_recorded = True

        ctx = ChatContext(question=question, thread_id=thread_id)
        ctx = self.pipeline.run_before(ctx)

        if ctx.blocked_reply is not None:
            ctx.route = "blocked"
            ctx.reply = ctx.blocked_reply
            ctx = self.pipeline.run_after(ctx)
            mark_first_token()
            timings["total_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
            self._log_latency(ctx, timings)
            yield {
                "event": "meta",
                "data": {
                    "thread_id": thread_id,
                    "route": ctx.route,
                    "rewritten_question": None,
                    "sources": [],
                },
            }
            yield {"event": "delta", "data": {"content": ctx.reply}}
            yield {"event": "done", "data": {"timings": timings}}
            return

        question = ctx.question

        # 阶段 1: 非阻塞 PG 读取会话与历史
        t0 = time.perf_counter()
        history_messages = await asyncio.to_thread(self._load_session_history, thread_id)
        timings["pg_read_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        # 路由 1: 历史问题查询
        if self.is_history_question(question):
            ctx.route = "history"
            ctx.reply = self._build_history_answer(history_messages)
            ctx = self.pipeline.run_after(ctx)
            mark_first_token()
            yield {
                "event": "meta",
                "data": {
                    "thread_id": thread_id,
                    "route": ctx.route,
                    "rewritten_question": None,
                    "sources": [],
                },
            }
            yield {"event": "delta", "data": {"content": ctx.reply}}

            t_w = time.perf_counter()
            await asyncio.to_thread(
                self._save_turn_messages,
                thread_id,
                question,
                ctx.reply,
                None,
                {"type": "history_query", **ctx.meta},
            )
            timings["pg_write_ms"] = round((time.perf_counter() - t_w) * 1000, 1)
            timings["total_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
            self._log_latency(ctx, timings)
            yield {"event": "done", "data": {"timings": timings}}
            return

        # 路由 2: 身份与产品信息检索 Agent
        if info_agent.is_identity_query(question):
            ctx.route = "info_agent"
            t_r = time.perf_counter()
            info_res = await asyncio.to_thread(info_agent.answer, question, self.llm)
            timings["retrieve_ms"] = round((time.perf_counter() - t_r) * 1000, 1)
            r_metrics = rag_retriever.get_last_metrics()
            timings["embed_ms"] = r_metrics.get("embed_ms", 0.0)
            timings["embed_cache_hit"] = r_metrics.get("cache_hit", False)
            timings["milvus_ms"] = r_metrics.get("milvus_ms", 0.0)

            ctx.reply = info_res["reply"]
            ctx.sources = info_res["sources"]
            ctx = self.pipeline.run_after(ctx)
            mark_first_token()

            yield {
                "event": "meta",
                "data": {
                    "thread_id": thread_id,
                    "route": ctx.route,
                    "rewritten_question": None,
                    "sources": ctx.sources,
                },
            }
            yield {"event": "delta", "data": {"content": ctx.reply}}

            t_w = time.perf_counter()
            await asyncio.to_thread(
                self._save_turn_messages,
                thread_id,
                question,
                ctx.reply,
                None,
                {"type": "info_agent", "sources": ctx.sources, **ctx.meta},
            )
            timings["pg_write_ms"] = round((time.perf_counter() - t_w) * 1000, 1)
            timings["total_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
            self._log_latency(ctx, timings)
            yield {"event": "done", "data": {"timings": timings}}
            return

        # 路由 3: 按需问题改写 + RAG 检索 + 流式 LLM 生成
        ctx.route = "rag"

        # 阶段 2: 异步意图改写
        t_rw = time.perf_counter()
        standalone_question, did_rewrite = await self.arewrite_question(question, history_messages)
        timings["rewrite_ms"] = round((time.perf_counter() - t_rw) * 1000, 1)
        timings["rewritten"] = did_rewrite
        ctx.rewritten_question = standalone_question if did_rewrite else None
        ctx.meta["rewritten"] = did_rewrite


        # 阶段 3 & 4: 非阻塞 Embedding + Milvus 检索（Top-3 并过滤低于阈值的尾部噪声）
        t_ret = time.perf_counter()
        raw_hits = await asyncio.to_thread(rag_retriever.retrieve, standalone_question, 3)
        hits = [h for h in raw_hits if h.get("score", 0.0) >= settings.score_threshold]
        timings["retrieve_ms"] = round((time.perf_counter() - t_ret) * 1000, 1)
        r_metrics = rag_retriever.get_last_metrics()
        timings["embed_ms"] = r_metrics.get("embed_ms", 0.0)
        timings["embed_cache_hit"] = r_metrics.get("cache_hit", False)
        timings["milvus_ms"] = r_metrics.get("milvus_ms", 0.0)

        top_score = hits[0]["score"] if hits else (raw_hits[0]["score"] if raw_hits else 0.0)

        if not hits:

            ctx.reply = (
                "我不知道。当前知识库主要包含产品套餐、售价与增购、订单与 API 额度、"
                "店铺与权限、数据保留、退款及发票等信息，没有找到与您问题相关的内容。"
            )
            ctx = self.pipeline.run_after(ctx)
            mark_first_token()
            yield {
                "event": "meta",
                "data": {
                    "thread_id": thread_id,
                    "route": ctx.route,
                    "rewritten_question": ctx.rewritten_question,
                    "sources": [],
                },
            }
            yield {"event": "delta", "data": {"content": ctx.reply}}

            t_w = time.perf_counter()
            await asyncio.to_thread(
                self._save_turn_messages,
                thread_id,
                question,
                ctx.reply,
                ctx.rewritten_question,
                {"top_score": top_score, "fallback": True, **ctx.meta},
            )
            timings["pg_write_ms"] = round((time.perf_counter() - t_w) * 1000, 1)
            timings["total_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
            self._log_latency(ctx, timings)
            yield {"event": "done", "data": {"timings": timings}}
            return

        ctx.sources = [
            {
                "chunk_id": h.get("chunk_id"),
                "type": h.get("type"),
                "score": round(float(h.get("score", 0.0)), 4),
                "source": h.get("source"),
                "snippet": h.get("text", "")[:120],
            }
            for h in hits
        ]

        # 检索完成立即推送 meta 事件，让前端先展示改写意图与知识库溯源
        yield {
            "event": "meta",
            "data": {
                "thread_id": thread_id,
                "route": ctx.route,
                "rewritten_question": ctx.rewritten_question,
                "sources": ctx.sources,
            },
        }

        # 阶段 5: 流式调用主回答 LLM
        context = rag_retriever.format_context(hits)
        user_prompt = f"""请根据以下上下文回答用户的问题。

上下文：
{context}

用户问题：{standalone_question}
"""
        t_llm = time.perf_counter()
        chunks: list[str] = []
        try:
            async for chunk in self.llm.astream(
                [
                    SystemMessage(content=CUSTOMER_SERVICE_SYSTEM_PROMPT),
                    HumanMessage(content=user_prompt),
                ]
            ):
                piece = _extract_chunk_text(chunk)
                if piece:
                    mark_first_token()
                    chunks.append(piece)
                    yield {"event": "delta", "data": {"content": piece}}
        except Exception as exc:
            yield {"event": "error", "data": {"detail": f"模型流式生成异常: {exc}"}}
            return

        timings["llm_ms"] = round((time.perf_counter() - t_llm) * 1000, 1)
        ctx.reply = "".join(chunks)
        ctx = self.pipeline.run_after(ctx)

        # 阶段 6: 非阻塞 PG 写入
        t_w = time.perf_counter()
        await asyncio.to_thread(
            self._save_turn_messages,
            thread_id,
            question,
            ctx.reply,
            ctx.rewritten_question,
            {"top_score": top_score, "sources": ctx.sources, **ctx.meta},
        )
        timings["pg_write_ms"] = round((time.perf_counter() - t_w) * 1000, 1)
        timings["total_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
        self._log_latency(ctx, timings)

        yield {"event": "done", "data": {"timings": timings}}

    async def achat(self, question: str, thread_id: str = "default_user") -> dict[str, Any]:
        """非流式异步兼容接口（供 /api/chat 与测速脚本使用）。"""
        meta: dict[str, Any] = {}
        parts: list[str] = []
        async for evt in self.astream_chat(question=question, thread_id=thread_id):
            if evt["event"] == "meta":
                meta = evt["data"]
            elif evt["event"] == "delta":
                parts.append(evt["data"].get("content", ""))
            elif evt["event"] == "error":
                raise RuntimeError(evt["data"].get("detail", "对话生成失败"))

        return {
            "thread_id": thread_id,
            "reply": "".join(parts).strip(),
            "rewritten_question": meta.get("rewritten_question"),
            "sources": meta.get("sources", []),
        }

    def chat(self, question: str, thread_id: str = "default_user") -> dict[str, Any]:
        """保留同步入口，兼容直接调用同步方法的测试脚本。"""
        return asyncio.run(self.achat(question=question, thread_id=thread_id))

    async def aclear_history(self, thread_id: str) -> None:
        await asyncio.to_thread(postgres_store.clear_session, thread_id)

    def clear_history(self, thread_id: str) -> None:
        postgres_store.clear_session(thread_id)


agent_service = CustomerAgentService()