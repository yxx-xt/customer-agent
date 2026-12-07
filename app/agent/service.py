import asyncio, os, re, time
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from app.agent.info_agent import info_agent
from app.agent.middleware import AuditMiddleware, ChatContext, GuardrailMiddleware, InputSanitizeMiddleware, \
    MiddlewarePipeline, OutputValidationMiddleware, RateLimitMiddleware, TimingMiddleware
from app.agent.prompts import CUSTOMER_SERVICE_SYSTEM_PROMPT, build_rewrite_prompt
from app.agent.stream_processor import StreamChunkProcessor
from app.config import settings
from app.db.postgres import postgres_store
from app.rag.retriever import rag_retriever

KWS = ["前面问了", "之前问了", "我问过什么", "问了什么问题", "历史问题", "刚才问了", "上一句", "上一个问题",
       "我都问了什么", "对话记录", "聊天记录", "问过哪些"]
P_GRT = re.compile(r"^(那|那么)?(你好|您好|哈喽|hello|hi|在吗|在不在|谢谢|感谢|好的|行|明白|知道了|没事了)[！!？?。.~～]*$",
                   re.I)
P_CRF = re.compile(
    r"(它们|它|这个|那个|这些|那些|该版本|该套餐|这款|此版本|前者|后者|两者|二者|刚才|刚刚|上面|前面|之前|上文|提到的|说的|讲的|这么短|这么贵|这么少|这么低|这么高|太短了|太贵了|太少了|不够用|测不完|用不完)")
P_CRS = re.compile(r"(刚才|刚刚|上面|前面|之前|上文|提到的|说的|讲的|前者|后者|两者|二者)")
P_MUL = re.compile(r"(前者|后者|两者|二者|它们|哪个|哪款|对比|区别|不同|各自|分别)")
P_SGL = re.compile(r"(该版本|该套餐|这款|此版本|这个|那个|它)")
P_SHT = re.compile(
    r"(^(那|那么|还有|另外|如果|要是|不过|但是|然后)|(年付|月付|按年|按月|续费|续期|延长|延期|试用|体验|升级|降级|增购|超出|超额|到期|过期|优惠|折扣|私有化|怎么收费|多少钱|怎么算|包含多少|限制吗)|呢[？?]?$)")
ENTS, ALL_ENTS = ("试用版", "基础版", "专业版", "企业版"), ("试用版", "基础版", "专业版", "企业版", "星云智仓")
TOPS = ("发票", "抬头", "税号", "账号", "密码", "工单", "优惠券", "代金券", "合同", "协议", "退款", "账单")


def _text(c): return "".join(
    str(i.get("text", i)) if isinstance(i, dict) else str(i) for i in getattr(c, "content", "")) if isinstance(
    getattr(c, "content", ""), list) else str(getattr(c, "content", "") or "")


def _err(e): return ("UPSTREAM_TIMEOUT", "服务响应超时，请稍后重试。") if isinstance(e, (
TimeoutError, asyncio.TimeoutError)) else ("RETRIEVAL_UNAVAILABLE", "知识库检索服务暂时不可用，请稍后重试。") if any(
    x in type(e).__name__ for x in ("Milvus", "Embedding", "GoogleGenerativeAI")) else (
"INTERNAL_ERROR", "系统处理请求时发生异常，请稍后重试。")


class CustomerAgentService:
    def __init__(self):
        self._llm, self._llm_loop, self._rw_pair, self._rw_loop, self._rw_lbl = None, None, None, None, "-"
        self.en_rw = os.getenv("ENABLE_QUESTION_REWRITE", "true").lower() not in ("0", "false", "no", "off")
        self.pipeline = MiddlewarePipeline(
            [AuditMiddleware(), TimingMiddleware(), RateLimitMiddleware(settings.rate_limit_per_minute, 60),
             InputSanitizeMiddleware(500), GuardrailMiddleware(), OutputValidationMiddleware()])

    @property
    def llm(self):
        try:
            loop = asyncio.get_running_loop()
        except:
            loop = None
        if not self._llm or self._llm_loop is not loop:
            self._llm, self._llm_loop = ChatOpenAI(model=settings.llm_model, api_key=settings.zhipuai_api_key,
                                                   base_url=settings.zhipuai_base_url, temperature=0, timeout=15,
                                                   max_retries=0, reasoning_effort="low"), loop
        return self._llm

    @property
    def rewrite_llm(self):
        try:
            loop = asyncio.get_running_loop()
        except:
            loop = None
        if not self._rw_pair or getattr(self, "_rw_loop", None) is not loop:
            mdl, kw = (getattr(settings, "rewrite_llm_model", "") or os.getenv("REWRITE_LLM_MODEL",
                                                                               "glm-4-flashx")).strip(), {
                "api_key": settings.zhipuai_api_key, "base_url": settings.zhipuai_base_url, "temperature": 0}
            self._rw_pair = (ChatOpenAI(model=mdl, max_tokens=48, timeout=10, max_retries=1, **kw),
                             ChatOpenAI(model=settings.llm_model, max_tokens=256, timeout=15, max_retries=0,
                                        reasoning_effort="low", **kw))
            self._rw_lbl, self._rw_loop = f"zhipu:{mdl}", loop
        return self._rw_pair

    def needs_rewrite(self, q, msgs):
        if not self.en_rw or P_GRT.match(q := q.strip()) or not [m for m in msgs if
                                                                 m.get("role") in ("user", "assistant")][
                                                                -6:]: return False
        es, crs = [e for e in ENTS if e in q], bool(P_CRS.search(q))
        if (len(es) >= 2 and not crs) or (not es and not crs and any(t in q for t in TOPS)): return False
        return bool(P_CRF.search(q) or (not any(e in q for e in ALL_ENTS) and len(q) <= 18 and P_SHT.search(q)))

    def _fast_rw(self, q, msgs):
        es, p = [e for e in ENTS if e in (q := q.strip())], P_SGL.search(q)
        if len(es) == 1: return P_SGL.sub(es[0], q, 1) if p and q.find(es[0]) < p.start() else q
        if len(es) > 1 or P_MUL.search(q): return None
        for m in reversed([m for m in msgs if m.get("role") in ("user", "assistant")][-6:]):
            if f := [e for e in ENTS if e in (m.get("content") or "")]:
                return P_SGL.sub(f[0], q, 1) if p else (
                    f"{f[0]}{re.sub(r'^(那|那么|还有|另外)[，,\s]*', '', q)}" if len(f) == 1 else None)

    async def arewrite_question(self, q, msgs):
        if not self.needs_rewrite(q, msgs): return q, False
        if (fq := self._fast_rw(q, msgs)) and fq != q:
            self._rw_lbl = "rule:fast-path"
            return fq, True
        ht = "\n".join(
            f"{'用户' if m.get('role') == 'user' else '客服'}：{(m.get('content') or '').strip()[:140]}" for m in
            [x for x in msgs if x.get("role") in ("user", "assistant")][-4:])
        p1, p2 = self.rewrite_llm
        self._rw_lbl = f"zhipu:{p1.model_name}"
        try:
            res = await p1.ainvoke(build_rewrite_prompt(q, ht))
        except Exception:
            self._rw_lbl, res = f"fallback->{p2.model_name}", await p2.ainvoke(build_rewrite_prompt(q, ht))
        ans = re.sub(r"^(输出|改写后的问题|问题)[:：]\s*", "", _text(res).splitlines()[0].strip()).strip("「」\"'")
        return (ans, True) if ans and len(ans) <= max(len(q) * 3, 45) and not any(
            k in ans for k in ("您好", "抱歉", "根据", "为您", "可以的", "不支持，", "支持，")) else (q, False)

    async def astream_chat(self, q: str, tid: str, uid=None):
        ctx = ChatContext(question=q, thread_id=tid, user_id=uid)
        ex = self.pipeline.start(ctx)
        try:
            await ex.run_on_request();
            await ex.run_before()
            if ctx.is_blocked:
                ctx.mark_first_token()
                yield {"event": "meta", "data": {"request_id": ctx.request_id, "thread_id": tid, "route": ctx.route,
                                                 "rewritten_question": ctx.rewritten_question, "sources": ctx.sources}}
                ctx.meta_sent = True
                yield {"event": "delta", "data": {"content": ctx.reply}}
                await ex.run_finish()
                yield {"event": "done", "data": {"timings": dict(ctx.timings)}}
                return

            t_biz = time.perf_counter()
            if any(k in q for k in KWS):
                ctx.route, t0 = "history", time.perf_counter()
                hm = await asyncio.to_thread(postgres_store.get_messages, tid, 50)
                ctx.record_stage("pg_read", (time.perf_counter() - t0) * 1000)
                u_qs = [f"{i}. {m['content']}" for i, m in enumerate((x for x in hm if x.get("role") == "user" and not (
                            x.get("metadata") or {}).get("exclude_from_context")), 1)]
                ctx.reply, ctx.user_persist_meta, ctx.assistant_persist_meta = "您在本次对话中问过以下问题：\n" + "\n".join(
                    u_qs) if u_qs else "我们还没有开始对话，您还没有问过问题。", {"exclude_from_context": True}, {
                    "type": "history_query", "exclude_from_context": True}
            elif info_agent.is_identity_query(q):
                ctx.route, t0 = "info_agent", time.perf_counter()
                ir = await asyncio.to_thread(info_agent.answer, q, self.llm)
                ctx.record_stage("retrieve", (time.perf_counter() - t0) * 1000)
                rm = rag_retriever.get_last_metrics()
                ctx.timings.update({"embed_ms": rm.get("embed_ms", 0.0), "embed_cache_hit": rm.get("cache_hit", False),
                                    "milvus_ms": rm.get("milvus_ms", 0.0)})
                ctx.reply, ctx.sources, ctx.assistant_persist_meta = ir["reply"], ir["sources"], {"type": "info_agent",
                                                                                                  "sources": ir[
                                                                                                      "sources"]}
            else:
                ctx.route, t0 = "rag", time.perf_counter()
                rc = await asyncio.to_thread(postgres_store.get_rewrite_context, tid, 8)
                ctx.record_stage("pg_read", (time.perf_counter() - t0) * 1000)
                t0 = time.perf_counter()
                sq, dr = await self.arewrite_question(q, rc)
                ctx.record_stage("rewrite", (time.perf_counter() - t0) * 1000)
                ctx.timings.update({"rewritten": dr, "rewrite_engine": self._rw_lbl})
                ctx.rewritten_question = ctx.meta["rewritten"] = sq if dr else None
                t0 = time.perf_counter()
                rh = await asyncio.to_thread(rag_retriever.retrieve, sq, settings.rag_final_top_k)
                hits = [h for h in rh if h.get("score", 0.0) >= settings.score_threshold]
                ctx.record_stage("retrieve", (time.perf_counter() - t0) * 1000)
                rm = rag_retriever.get_last_metrics()
                ctx.timings.update({"embed_ms": rm.get("embed_ms", 0.0), "embed_cache_hit": rm.get("cache_hit", False),
                                    "milvus_ms": rm.get("milvus_ms", 0.0), "bm25_ms": rm.get("bm25_ms", 0.0),
                                    "rerank_ms": rm.get("rerank_ms", 0.0),
                                    "rerank_engine": rm.get("rerank_engine", "-"),
                                    "merged_candidates": rm.get("merged_candidates", 0)})
                top_s = hits[0]["score"] if hits else (rh[0]["score"] if rh else 0.0)

                if not hits:
                    ctx.reply, ctx.user_persist_meta, ctx.assistant_persist_meta = "我不知道。当前知识库主要包含产品套餐、售价与增购、订单与 API 额度、店铺与权限、数据保留、退款及发票等信息，没有找到与您问题相关的内容。", {
                        "exclude_from_context": True}, {"top_score": top_s, "fallback": True,
                                                        "exclude_from_context": True}
                else:
                    ctx.sources = [{"chunk_id": h.get("chunk_id"), "type": h.get("type"),
                                    "score": round(float(h.get("score", 0.0)), 4), "source": h.get("source"),
                                    "snippet": h.get("text", "")[:120]} for h in hits]
                    yield {"event": "meta", "data": {"request_id": ctx.request_id, "thread_id": tid, "route": ctx.route,
                                                     "rewritten_question": ctx.rewritten_question,
                                                     "sources": ctx.sources}}
                    ctx.meta_sent = True
                    sp, chks, t0 = StreamChunkProcessor(), [], time.perf_counter()
                    ctx.mark_model_start()
                    async for c in self.llm.astream([SystemMessage(content=CUSTOMER_SERVICE_SYSTEM_PROMPT),
                                                     HumanMessage(
                                                             content=f"请根据以下上下文回答用户的问题。\n\n上下文：\n{rag_retriever.format_context(hits)}\n\n用户问题：{sq}\n")]):
                        if p := sp.process(_text(c)):
                            ctx.mark_first_token();
                            ctx.emitted_chars = sp.emitted_chars
                            chks.append(p)
                            yield {"event": "delta", "data": {"content": p}}
                    ctx.record_stage("llm", (time.perf_counter() - t0) * 1000)
                    ctx.reply, ctx.assistant_persist_meta = "".join(chks), {"top_score": top_s, "sources": ctx.sources}

            await ex.run_after()
            ctx.record_stage("business", (time.perf_counter() - t_biz) * 1000)
            if not getattr(ctx, "has_streamed_to_client", False) and not ctx.is_blocked:
                ctx.mark_first_token()
                if not ctx.meta_sent:
                    yield {"event": "meta", "data": {"request_id": ctx.request_id, "thread_id": tid, "route": ctx.route,
                                                     "rewritten_question": ctx.rewritten_question,
                                                     "sources": ctx.sources}}
                    ctx.meta_sent = True
                if ctx.reply: yield {"event": "delta", "data": {"content": ctx.reply}}

            t0 = time.perf_counter()
            await asyncio.to_thread(postgres_store.add_turn_messages, tid, q, ctx.reply, ctx.rewritten_question,
                                    ctx.user_persist_meta, {**ctx.assistant_persist_meta, **ctx.meta})
            ctx.record_stage("pg_write", (time.perf_counter() - t0) * 1000)
            await ex.run_finish()
            yield {"event": "done", "data": {"timings": dict(ctx.timings)}}

        except (asyncio.CancelledError, GeneratorExit):
            await ex.run_cancel(); raise
        except Exception as e:
            cd, msg = _err(e)
            await ex.run_error(e, public_code=cd, public_message=msg)
            yield {"event": "error", "data": {"code": getattr(ctx, "public_error_code", cd),
                                              "message": getattr(ctx, "public_error_message", msg),
                                              "detail": getattr(ctx, "public_error_message", msg),
                                              "request_id": ctx.request_id}}
        finally:
            await ex.run_finish()

    async def achat(self, q: str, tid: str, uid=None):
        m, p = {}, []
        async for e in self.astream_chat(q, tid, uid):
            if e["event"] == "meta":
                m = e["data"]
            elif e["event"] == "delta":
                p.append(e["data"].get("content", ""))
            elif e["event"] == "error":
                raise RuntimeError(e["data"].get("message", "生成失败"))
        return {"request_id": m.get("request_id"), "thread_id": tid, "reply": "".join(p).strip(),
                "rewritten_question": m.get("rewritten_question"), "sources": m.get("sources", [])}

    def chat(self, q, tid, uid=None):
        return asyncio.run(self.achat(q, tid, uid))

    async def aclear_history(self, tid):
        await asyncio.to_thread(postgres_store.clear_session, tid)

    def clear_history(self, tid):
        postgres_store.clear_session(tid)


agent_service = CustomerAgentService()