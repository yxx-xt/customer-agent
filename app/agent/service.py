import asyncio
import os
import re
import time
from typing import Any, AsyncIterator
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from app.agent.info_agent import info_agent
from app.agent.middleware import (
    AuditMiddleware,
    ChatContext,
    GuardrailMiddleware,
    InputSanitizeMiddleware,
    MiddlewarePipeline,
    OutputValidationMiddleware,
    RateLimitMiddleware,
    TimingMiddleware,
)
from app.agent.prompts import (
    CUSTOMER_SERVICE_SYSTEM_PROMPT,
    build_rewrite_prompt,
)
from app.agent.stream_processor import StreamChunkProcessor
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

GREETING_OR_FILLER_PATTERN = re.compile(
    r"^(那|那么)?(你好|您好|哈喽|hello|hi|在吗|在不在|谢谢|感谢|好的|行|明白|知道了|没事了)[！!？?。.~～]*$",
    re.IGNORECASE,
)

COREFERENCE_PATTERN = re.compile(
    r"(它们|它|这个|那个|这些|那些|该版本|该套餐|这款|此版本|前者|后者|两者|二者|"
    r"刚才|刚刚|上面|前面|之前|上文|提到的|说的|讲的|"
    r"这么短|这么贵|这么少|这么低|这么高|太短了|太贵了|太少了|不够用|测不完|用不完)"
)

CROSS_TURN_CUE_PATTERN = re.compile(
    r"(刚才|刚刚|上面|前面|之前|上文|提到的|说的|讲的|前者|后者|两者|二者)"
)

MULTI_ENTITY_CUE_PATTERN = re.compile(
    r"(前者|后者|两者|二者|它们|哪个|哪款|对比|区别|不同|各自|分别)"
)

SINGULAR_PRONOUN_PATTERN = re.compile(r"(该版本|该套餐|这款|此版本|这个|那个|它)")

SHORT_FOLLOWUP_PATTERN = re.compile(
    r"(^(那|那么|还有|另外|如果|要是|不过|但是|然后)|"
    r"(年付|月付|按年|按月|续费|续期|延长|延期|试用|体验|升级|降级|增购|超出|超额|到期|过期|优惠|折扣|私有化|怎么收费|多少钱|怎么算|包含多少|限制吗)|"
    r"呢[？?]?$)"
)

EXPLICIT_ENTITY_KEYWORDS = ("试用版", "基础版", "专业版", "企业版")
ALL_ENTITY_KEYWORDS = ("试用版", "基础版", "专业版", "企业版", "星云智仓")

# 独立事务/单据主题词（用于识别句内自指代，如“发票开错抬头了，这个能重开吗？”）
LOCAL_TOPIC_NOUNS = (
    "发票",
    "抬头",
    "税号",
    "账号",
    "密码",
    "工单",
    "优惠券",
    "代金券",
    "合同",
    "协议",
    "退款",
    "账单",
)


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


def _classify_public_error(exc: Exception) -> tuple[str, str]:
    """将内部异常映射为对外安全的公开错误码与提示语"""
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return "UPSTREAM_TIMEOUT", "服务响应超时，请稍后重试。"
    err_name = type(exc).__name__
    if "Milvus" in err_name or "Embedding" in err_name or "GoogleGenerativeAI" in err_name:
        return "RETRIEVAL_UNAVAILABLE", "知识库检索服务暂时不可用，请稍后重试。"
    return "INTERNAL_ERROR", "系统处理请求时发生异常，请稍后重试。"


class CustomerAgentService:
    def __init__(self) -> None:
        self._llm: ChatOpenAI | None = None
        self._llm_loop: asyncio.AbstractEventLoop | None = None
        self._rewrite_pair: tuple[ChatOpenAI, ChatOpenAI] | None = None
        self._rewrite_llm_loop: asyncio.AbstractEventLoop | None = None
        self._rewrite_model_label: str = "-"
        self.enable_rewrite: bool = (
            os.getenv("ENABLE_QUESTION_REWRITE", "true").strip().lower()
            not in ("0", "false", "no", "off")
        )
        self.pipeline = MiddlewarePipeline(
            [
                AuditMiddleware(),
                TimingMiddleware(),
                RateLimitMiddleware(
                    max_requests=settings.rate_limit_per_minute,
                    window_seconds=60,
                ),
                InputSanitizeMiddleware(max_len=500),
                GuardrailMiddleware(),
                OutputValidationMiddleware(),
            ]
        )

    @property
    def llm(self) -> ChatOpenAI:
        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None

        if self._llm is None or (
            current_loop is not None and self._llm_loop is not current_loop
        ):
            self._llm = ChatOpenAI(
                model=settings.llm_model,
                api_key=settings.zhipuai_api_key,
                base_url=settings.zhipuai_base_url,
                temperature=0,
                timeout=15,
                max_retries=0,
                reasoning_effort="low",
            )
            self._llm_loop = current_loop
        return self._llm

    @property
    def rewrite_llm(self) -> tuple[ChatOpenAI, ChatOpenAI]:
        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None

        if self._rewrite_pair is None or (
            current_loop is not None
            and getattr(self, "_rewrite_llm_loop", None) is not current_loop
        ):
            rw_model = (
                getattr(settings, "rewrite_llm_model", "")
                or os.getenv("REWRITE_LLM_MODEL", "glm-4-flashx")
            ).strip()

            primary_client = ChatOpenAI(
                model=rw_model,
                api_key=settings.zhipuai_api_key,
                base_url=settings.zhipuai_base_url,
                temperature=0,
                max_tokens=48,
                timeout=10,
                max_retries=1,
            )
            fallback_client = ChatOpenAI(
                model=settings.llm_model,
                api_key=settings.zhipuai_api_key,
                base_url=settings.zhipuai_base_url,
                temperature=0,
                max_tokens=256,
                timeout=15,
                max_retries=0,
                reasoning_effort="low",
            )
            self._rewrite_pair = (primary_client, fallback_client)
            self._rewrite_model_label = f"zhipu:{rw_model}"
            self._rewrite_llm_loop = current_loop
        return self._rewrite_pair

    @staticmethod
    def is_history_question(question: str) -> bool:
        return any(kw in question for kw in HISTORY_KEYWORDS)

    def _build_history_answer(self, messages: list[dict[str, Any]]) -> str:
        user_questions = [
            f"{idx}. {msg['content']}"
            for idx, msg in enumerate(
                (
                    m
                    for m in messages
                    if m.get("role") == "user"
                    and not (m.get("metadata") or {}).get("exclude_from_context")
                ),
                1,
            )
        ]
        if not user_questions:
            return "我们还没有开始对话，您还没有问过问题。"
        return "您在本次对话中问过以下问题：\n" + "\n".join(user_questions)

    def needs_rewrite(self, question: str, messages: list[dict[str, Any]]) -> bool:
        if not self.enable_rewrite:
            return False

        q = question.strip()
        if GREETING_OR_FILLER_PATTERN.match(q):
            return False

        recent = [m for m in messages if m.get("role") in ("user", "assistant")][-6:]
        if not recent:
            return False

        explicit_products = [ent for ent in EXPLICIT_ENTITY_KEYWORDS if ent in q]
        has_cross_turn_cue = bool(CROSS_TURN_CUE_PATTERN.search(q))

        # 守卫 1：句内已同时包含两个及以上产品实体且无跨轮回指词（如“企业版的API额度，它和基础版比哪个更高？”）
        if len(explicit_products) >= 2 and not has_cross_turn_cue:
            return False

        # 守卫 2：句内自指代陷阱（如“发票开错抬头了，这个能重开吗？”）——未提产品名但自带独立事务主体且无跨轮回指词
        if (
            not explicit_products
            and not has_cross_turn_cue
            and any(topic in q for topic in LOCAL_TOPIC_NOUNS)
        ):
            return False

        if COREFERENCE_PATTERN.search(q):
            return True

        has_explicit_entity = any(ent in q for ent in ALL_ENTITY_KEYWORDS)
        if not has_explicit_entity and len(q) <= 18 and SHORT_FOLLOWUP_PATTERN.search(q):
            return True

        return False

    @staticmethod
    def _apply_entity_template(question: str, entity: str) -> str:
        q = question.strip()
        if SINGULAR_PRONOUN_PATTERN.search(q):
            return SINGULAR_PRONOUN_PATTERN.sub(entity, q, count=1)
        cleaned_q = re.sub(r"^(那|那么|还有|另外)[，,\s]*", "", q)
        return f"{entity}{cleaned_q}"

    @classmethod
    def _try_fast_single_entity_rewrite(
        cls, question: str, messages: list[dict[str, Any]]
    ) -> str | None:
        q = question.strip()
        local_entities = [ent for ent in EXPLICIT_ENTITY_KEYWORDS if ent in q]
        pron_match = SINGULAR_PRONOUN_PATTERN.search(q)

        # 情形 A：当前句本身已显式点名 1 个产品实体（如“回到刚才问的专业版，它支持按月付吗？”）
        if len(local_entities) == 1:
            local_ent = local_entities[0]
            if pron_match:
                # 实体出现在代词之前 -> 代词回指本句实体（“专业版，它...”），直接用本句实体替换
                if q.find(local_ent) < pron_match.start():
                    return SINGULAR_PRONOUN_PATTERN.sub(local_ent, q, count=1)
                # 代词出现在新实体之前（“买了它，升到专业版...”）-> 代词指代历史实体，继续向下查历史
            else:
                return q

        if len(local_entities) > 1 or MULTI_ENTITY_CUE_PATTERN.search(q):
            return None

        recent = [m for m in messages if m.get("role") in ("user", "assistant")][-6:]
        user_msgs = [m for m in recent if m.get("role") == "user"]

        for msg in reversed(user_msgs):
            content = msg.get("content") or ""
            found = [ent for ent in EXPLICIT_ENTITY_KEYWORDS if ent in content]
            if not found:
                continue
            if len(found) > 1:
                return None
            return cls._apply_entity_template(q, found[0])

        for msg in reversed(recent):
            content = msg.get("content") or ""
            found = [ent for ent in EXPLICIT_ENTITY_KEYWORDS if ent in content]
            if not found:
                continue
            if len(found) > 1:
                return None
            return cls._apply_entity_template(q, found[0])

        return None

    @staticmethod
    def _build_history_text(messages: list[dict[str, Any]]) -> str:
        recent = [m for m in messages if m.get("role") in ("user", "assistant")][-4:]
        history_lines = []
        for msg in recent:
            role_cn = "用户" if msg.get("role") == "user" else "客服"
            content = (msg.get("content") or "").strip()
            if msg.get("role") == "assistant" and len(content) > 140:
                content = content[:140] + "..."
            history_lines.append(f"{role_cn}：{content}")
        return "\n".join(history_lines)

    @staticmethod
    def _clean_rewritten_text(raw: str, fallback: str) -> tuple[str, bool]:
        text = (raw or "").strip()
        if not text:
            return fallback, False

        first_line = text.splitlines()[0].strip()
        for prefix in ("输出：", "输出:", "改写后的问题：", "改写后的问题:", "问题：", "问题:"):
            if first_line.startswith(prefix):
                first_line = first_line[len(prefix) :].strip()
        first_line = first_line.strip("「」\"'")

        answer_markers = ("您好", "抱歉", "根据", "为您", "可以的", "不支持，", "支持，")
        if (
            not first_line
            or len(first_line) > max(len(fallback) * 3, 45)
            or any(marker in first_line for marker in answer_markers)
        ):
            return fallback, False

        return first_line, first_line != fallback

    async def arewrite_question(
        self, question: str, messages: list[dict[str, Any]]
    ) -> tuple[str, bool]:
        if not self.needs_rewrite(question, messages):
            return question, False

        fast_rewritten = self._try_fast_single_entity_rewrite(question, messages)
        if fast_rewritten and fast_rewritten != question:
            self._rewrite_model_label = "rule:fast-path"
            return fast_rewritten, True

        history_text = self._build_history_text(messages)
        prompt = build_rewrite_prompt(question, history_text)
        primary_rw, fallback_rw = self.rewrite_llm
        self._rewrite_model_label = f"zhipu:{primary_rw.model_name}"

        try:
            resp = await primary_rw.ainvoke(prompt)
        except Exception as exc:
            print(
                f"[Rewrite Fallback] {primary_rw.model_name} 失败({exc})，已切换 {fallback_rw.model_name}"
            )
            self._rewrite_model_label = f"fallback->{fallback_rw.model_name}"
            resp = await fallback_rw.ainvoke(prompt)

        return self._clean_rewritten_text(_extract_chunk_text(resp), question)

    @staticmethod
    def _build_meta_event(ctx: ChatContext) -> dict[str, Any]:
        return {
            "event": "meta",
            "data": {
                "request_id": ctx.request_id,
                "thread_id": ctx.thread_id,
                "route": ctx.route,
                "rewritten_question": ctx.rewritten_question,
                "sources": ctx.sources,
            },
        }

    async def _execute_history_route(self, ctx: ChatContext) -> None:
        ctx.route = "history"
        t0 = time.perf_counter()
        history_messages = await asyncio.to_thread(
            postgres_store.get_messages, ctx.thread_id, 50
        )
        ctx.record_stage("pg_read", (time.perf_counter() - t0) * 1000)

        ctx.reply = self._build_history_answer(history_messages)
        ctx.user_persist_meta = {"exclude_from_context": True}
        ctx.assistant_persist_meta = {
            "type": "history_query",
            "exclude_from_context": True,
        }

    async def _execute_info_route(self, ctx: ChatContext) -> None:
        ctx.route = "info_agent"
        t_r = time.perf_counter()
        info_res = await asyncio.to_thread(info_agent.answer, ctx.question, self.llm)
        ctx.record_stage("retrieve", (time.perf_counter() - t_r) * 1000)
        r_metrics = rag_retriever.get_last_metrics()
        ctx.timings["embed_ms"] = r_metrics.get("embed_ms", 0.0)
        ctx.timings["embed_cache_hit"] = r_metrics.get("cache_hit", False)
        ctx.timings["milvus_ms"] = r_metrics.get("milvus_ms", 0.0)

        ctx.reply = info_res["reply"]
        ctx.sources = info_res["sources"]
        ctx.assistant_persist_meta = {
            "type": "info_agent",
            "sources": ctx.sources,
        }

    async def _stream_rag_route(self, ctx: ChatContext) -> AsyncIterator[dict[str, Any]]:
        ctx.route = "rag"

        t0 = time.perf_counter()
        recent_context = await asyncio.to_thread(
            postgres_store.get_rewrite_context, ctx.thread_id, 8
        )
        ctx.record_stage("pg_read", (time.perf_counter() - t0) * 1000)

        t_rw = time.perf_counter()
        standalone_question, did_rewrite = await self.arewrite_question(
            ctx.question, recent_context
        )
        ctx.record_stage("rewrite", (time.perf_counter() - t_rw) * 1000)
        ctx.timings["rewritten"] = did_rewrite
        ctx.timings["rewrite_engine"] = self._rewrite_model_label
        ctx.rewritten_question = standalone_question if did_rewrite else None
        ctx.meta["rewritten"] = did_rewrite

        t_ret = time.perf_counter()
        raw_hits = await asyncio.to_thread(
            rag_retriever.retrieve, standalone_question, settings.rag_final_top_k
        )
        hits = [h for h in raw_hits if h.get("score", 0.0) >= settings.score_threshold]
        ctx.record_stage("retrieve", (time.perf_counter() - t_ret) * 1000)
        r_metrics = rag_retriever.get_last_metrics()
        ctx.timings["embed_ms"] = r_metrics.get("embed_ms", 0.0)
        ctx.timings["embed_cache_hit"] = r_metrics.get("cache_hit", False)
        ctx.timings["milvus_ms"] = r_metrics.get("milvus_ms", 0.0)
        ctx.timings["bm25_ms"] = r_metrics.get("bm25_ms", 0.0)
        ctx.timings["rerank_ms"] = r_metrics.get("rerank_ms", 0.0)
        ctx.timings["rerank_engine"] = r_metrics.get("rerank_engine", "-")
        ctx.timings["merged_candidates"] = r_metrics.get("merged_candidates", 0)

        top_score = (
            hits[0]["score"] if hits else (raw_hits[0]["score"] if raw_hits else 0.0)
        )

        if not hits:
            ctx.reply = (
                "我不知道。当前知识库主要包含产品套餐、售价与增购、订单与 API 额度、"
                "店铺与权限、数据保留、退款及发票等信息，没有找到与您问题相关的内容。"
            )
            ctx.user_persist_meta = {"exclude_from_context": True}
            ctx.assistant_persist_meta = {
                "top_score": top_score,
                "fallback": True,
                "exclude_from_context": True,
            }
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

        yield self._build_meta_event(ctx)
        ctx.meta_sent = True

        context = rag_retriever.format_context(hits)
        user_prompt = f"""请根据以下上下文回答用户的问题。

上下文：
{context}

用户问题：{standalone_question}
"""
        stream_processor = StreamChunkProcessor()
        ctx.mark_model_start()
        t_llm = time.perf_counter()
        chunks: list[str] = []

        async for chunk in self.llm.astream(
            [
                SystemMessage(content=CUSTOMER_SERVICE_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]
        ):
            piece = stream_processor.process(_extract_chunk_text(chunk))
            if piece:
                ctx.mark_first_token()
                ctx.emitted_chars = stream_processor.emitted_chars
                chunks.append(piece)
                yield {"event": "delta", "data": {"content": piece}}

        ctx.record_stage("llm", (time.perf_counter() - t_llm) * 1000)
        ctx.reply = "".join(chunks)
        ctx.assistant_persist_meta = {
            "top_score": top_score,
            "sources": ctx.sources,
        }

    async def astream_chat(
        self,
        question: str,
        thread_id: str,
        user_id: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """异步流式对话生成器：按生命周期严格执行前置拦截、统一路由收口、校验、持久化与终态审计"""
        ctx = ChatContext(question=question, thread_id=thread_id, user_id=user_id)
        execution = self.pipeline.start(ctx)

        try:
            await execution.run_on_request()
            await execution.run_before()

            if ctx.is_blocked:
                ctx.mark_first_token()
                yield self._build_meta_event(ctx)
                ctx.meta_sent = True
                yield {"event": "delta", "data": {"content": ctx.reply}}
                await execution.run_finish()
                yield {"event": "done", "data": {"timings": dict(ctx.timings)}}
                return

            t_biz = time.perf_counter()
            if self.is_history_question(ctx.question):
                await self._execute_history_route(ctx)
            elif info_agent.is_identity_query(ctx.question):
                await self._execute_info_route(ctx)
            else:
                async for event in self._stream_rag_route(ctx):
                    yield event

            await execution.run_after()
            ctx.record_stage("business", (time.perf_counter() - t_biz) * 1000)

            if not ctx.has_streamed_to_client:
                ctx.mark_first_token()
                if not ctx.meta_sent:
                    yield self._build_meta_event(ctx)
                    ctx.meta_sent = True
                yield {"event": "delta", "data": {"content": ctx.reply}}

            t_w = time.perf_counter()
            await asyncio.to_thread(
                postgres_store.add_turn_messages,
                ctx.thread_id,
                ctx.question,
                ctx.reply,
                ctx.rewritten_question,
                ctx.user_persist_meta,
                {**ctx.assistant_persist_meta, **ctx.meta},
            )
            ctx.record_stage("pg_write", (time.perf_counter() - t_w) * 1000)

            await execution.run_finish()
            yield {"event": "done", "data": {"timings": dict(ctx.timings)}}

        except (asyncio.CancelledError, GeneratorExit):
            await execution.run_cancel()
            raise
        except Exception as exc:
            public_code, public_message = _classify_public_error(exc)
            await execution.run_error(
                exc, public_code=public_code, public_message=public_message
            )
            yield {
                "event": "error",
                "data": {
                    "code": ctx.public_error_code,
                    "message": ctx.public_error_message,
                    "detail": ctx.public_error_message,
                    "request_id": ctx.request_id,
                },
            }
        finally:
            await execution.run_finish()

    async def achat(
        self,
        question: str,
        thread_id: str,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        meta: dict[str, Any] = {}
        parts: list[str] = []
        async for evt in self.astream_chat(
            question=question, thread_id=thread_id, user_id=user_id
        ):
            if evt["event"] == "meta":
                meta = evt["data"]
            elif evt["event"] == "delta":
                parts.append(evt["data"].get("content", ""))
            elif evt["event"] == "error":
                raise RuntimeError(evt["data"].get("message", "对话生成失败"))

        return {
            "request_id": meta.get("request_id"),
            "thread_id": thread_id,
            "reply": "".join(parts).strip(),
            "rewritten_question": meta.get("rewritten_question"),
            "sources": meta.get("sources", []),
        }

    def chat(
        self,
        question: str,
        thread_id: str,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        return asyncio.run(
            self.achat(question=question, thread_id=thread_id, user_id=user_id)
        )

    async def aclear_history(self, thread_id: str) -> None:
        await asyncio.to_thread(postgres_store.clear_session, thread_id)

    def clear_history(self, thread_id: str) -> None:
        postgres_store.clear_session(thread_id)


agent_service = CustomerAgentService()