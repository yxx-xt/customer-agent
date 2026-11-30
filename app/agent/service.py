import os
import re
import time
from typing import Any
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

    def rewrite_question(
        self, question: str, messages: list[dict[str, Any]]
    ) -> tuple[str, bool]:
        if not self.needs_rewrite(question, messages):
            return question, False

        recent = [m for m in messages if m.get("role") in ("user", "assistant")][-6:]
        history_lines = []
        for msg in recent:
            role_cn = "用户" if msg.get("role") == "user" else "客服"
            history_lines.append(f"{role_cn}：{msg.get('content', '')}")
        history_text = "\n".join(history_lines)

        resp = self.llm.invoke(build_rewrite_prompt(question, history_text))
        rewritten = (resp.content or "").strip()

        for prefix in ["改写后的问题：", "改写后的问题:", "问题：", "问题:"]:
            if rewritten.startswith(prefix):
                rewritten = rewritten[len(prefix) :].strip()

        final_q = rewritten or question
        return final_q, final_q != question

    @staticmethod
    def _log_latency(ctx: ChatContext, timings: dict[str, Any]) -> None:
        ctx.meta["timings"] = timings
        total = timings.get("total_ms", 0.0)
        cache_tag = "HIT" if timings.get("embed_cache_hit") else "MISS"
        print(
            f"[Latency] thread={ctx.thread_id} | route={ctx.route} | total={total}ms\n"
            f"  ├─ PG读取: {timings.get('pg_read_ms', 0.0)}ms\n"
            f"  ├─ 意图改写: {timings.get('rewrite_ms', 0.0)}ms (triggered={timings.get('rewritten', False)})\n"
            f"  ├─ 向量检索: {timings.get('retrieve_ms', 0.0)}ms "
            f"(Embedding: {timings.get('embed_ms', 0.0)}ms [cache={cache_tag}] | Milvus: {timings.get('milvus_ms', 0.0)}ms)\n"
            f"  ├─ 主模型生成: {timings.get('llm_ms', 0.0)}ms (model={settings.llm_model})\n"
            f"  └─ PG写入: {timings.get('pg_write_ms', 0.0)}ms"
        )

    def chat(self, question: str, thread_id: str = "default_user") -> dict[str, Any]:
        t_start = time.perf_counter()
        timings: dict[str, Any] = {}

        ctx = ChatContext(question=question, thread_id=thread_id)
        ctx = self.pipeline.run_before(ctx)

        if ctx.blocked_reply is not None:
            ctx.route = "blocked"
            ctx.reply = ctx.blocked_reply
            timings["total_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
            self._log_latency(ctx, timings)
            ctx = self.pipeline.run_after(ctx)
            return {
                "thread_id": thread_id,
                "reply": ctx.reply,
                "rewritten_question": None,
                "sources": [],
            }

        question = ctx.question

        # 阶段 1: PG 读取会话与历史
        t0 = time.perf_counter()
        postgres_store.ensure_session(thread_id)
        history_messages = postgres_store.get_messages(thread_id, limit=50)
        timings["pg_read_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        # 路由 1: 历史问题查询
        if self.is_history_question(question):
            ctx.route = "history"
            ctx.reply = self._build_history_answer(history_messages)
            t_w = time.perf_counter()
            postgres_store.add_message(thread_id, "user", question)
            timings["pg_write_ms"] = round((time.perf_counter() - t_w) * 1000, 1)
            timings["total_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
            self._log_latency(ctx, timings)
            ctx = self.pipeline.run_after(ctx)
            postgres_store.add_message(
                thread_id,
                "assistant",
                ctx.reply,
                metadata={"type": "history_query", **ctx.meta},
            )
            return {
                "thread_id": thread_id,
                "reply": ctx.reply,
                "rewritten_question": None,
                "sources": [],
            }

        # 路由 2: 身份与产品信息检索 Agent
        if info_agent.is_identity_query(question):
            ctx.route = "info_agent"
            t_r = time.perf_counter()
            info_res = info_agent.answer(question, llm=self.llm)
            timings["retrieve_ms"] = round((time.perf_counter() - t_r) * 1000, 1)
            r_metrics = rag_retriever.get_last_metrics()
            timings["embed_ms"] = r_metrics.get("embed_ms", 0.0)
            timings["embed_cache_hit"] = r_metrics.get("cache_hit", False)
            timings["milvus_ms"] = r_metrics.get("milvus_ms", 0.0)

            ctx.reply = info_res["reply"]
            ctx.sources = info_res["sources"]

            t_w = time.perf_counter()
            postgres_store.add_message(thread_id, "user", question)
            timings["pg_write_ms"] = round((time.perf_counter() - t_w) * 1000, 1)
            timings["total_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
            self._log_latency(ctx, timings)
            ctx = self.pipeline.run_after(ctx)
            postgres_store.add_message(
                thread_id,
                "assistant",
                ctx.reply,
                metadata={"type": "info_agent", "sources": ctx.sources, **ctx.meta},
            )
            return {
                "thread_id": thread_id,
                "reply": ctx.reply,
                "rewritten_question": None,
                "sources": ctx.sources,
            }

        # 路由 3: 按需问题改写 + RAG 检索 + LLM 生成
        ctx.route = "rag"

        # 阶段 2: 意图改写
        t_rw = time.perf_counter()
        standalone_question, did_rewrite = self.rewrite_question(question, history_messages)
        timings["rewrite_ms"] = round((time.perf_counter() - t_rw) * 1000, 1)
        timings["rewritten"] = did_rewrite
        ctx.rewritten_question = standalone_question if did_rewrite else None
        ctx.meta["rewritten"] = did_rewrite

        # 阶段 3 & 4: Embedding + Milvus 检索
        t_ret = time.perf_counter()
        hits = rag_retriever.retrieve(standalone_question, k=5)
        timings["retrieve_ms"] = round((time.perf_counter() - t_ret) * 1000, 1)
        r_metrics = rag_retriever.get_last_metrics()
        timings["embed_ms"] = r_metrics.get("embed_ms", 0.0)
        timings["embed_cache_hit"] = r_metrics.get("cache_hit", False)
        timings["milvus_ms"] = r_metrics.get("milvus_ms", 0.0)

        top_score = hits[0]["score"] if hits else 0.0

        if top_score < settings.score_threshold:
            ctx.reply = (
                "我不知道。当前知识库主要包含产品套餐、售价与增购、订单与 API 额度、"
                "店铺与权限、数据保留、退款及发票等信息，没有找到与您问题相关的内容。"
            )
            t_w = time.perf_counter()
            postgres_store.add_message(
                thread_id,
                "user",
                question,
                rewritten_question=ctx.rewritten_question,
            )
            timings["pg_write_ms"] = round((time.perf_counter() - t_w) * 1000, 1)
            timings["total_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
            self._log_latency(ctx, timings)
            ctx = self.pipeline.run_after(ctx)
            postgres_store.add_message(
                thread_id,
                "assistant",
                ctx.reply,
                rewritten_question=ctx.rewritten_question,
                metadata={"top_score": top_score, "fallback": True, **ctx.meta},
            )
            return {
                "thread_id": thread_id,
                "reply": ctx.reply,
                "rewritten_question": ctx.rewritten_question,
                "sources": [],
            }

        # 阶段 5: 主回答 LLM 生成
        context = rag_retriever.format_context(hits)
        user_prompt = f"""请根据以下上下文回答用户的问题。

上下文：
{context}

用户问题：{standalone_question}
"""
        t_llm = time.perf_counter()
        resp = self.llm.invoke(
            [
                SystemMessage(content=CUSTOMER_SERVICE_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]
        )
        timings["llm_ms"] = round((time.perf_counter() - t_llm) * 1000, 1)
        raw_reply = resp.content if isinstance(resp.content, str) else str(resp.content)

        ctx.reply = raw_reply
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

        # 阶段 6: PG 写入
        t_w = time.perf_counter()
        postgres_store.add_message(
            thread_id,
            "user",
            question,
            rewritten_question=ctx.rewritten_question,
        )
        timings["pg_write_ms"] = round((time.perf_counter() - t_w) * 1000, 1)
        timings["total_ms"] = round((time.perf_counter() - t_start) * 1000, 1)

        self._log_latency(ctx, timings)
        ctx = self.pipeline.run_after(ctx)

        postgres_store.add_message(
            thread_id,
            "assistant",
            ctx.reply,
            rewritten_question=ctx.rewritten_question,
            metadata={"top_score": top_score, "sources": ctx.sources, **ctx.meta},
        )

        return {
            "thread_id": thread_id,
            "reply": ctx.reply,
            "rewritten_question": ctx.rewritten_question,
            "sources": ctx.sources,
        }

    def clear_history(self, thread_id: str) -> None:
        postgres_store.clear_session(thread_id)


agent_service = CustomerAgentService()