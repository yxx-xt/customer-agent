from collections import deque
from dataclasses import dataclass, field
import re
import threading
import time
from typing import Any


@dataclass
class ChatContext:
    question: str
    thread_id: str = "default_user"
    route: str = "rag"
    rewritten_question: str | None = None
    reply: str = ""
    sources: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    blocked_reply: str | None = None
    start_ts: float = field(default_factory=time.perf_counter)


class BaseMiddleware:
    def before(self, ctx: ChatContext) -> ChatContext:
        return ctx

    def after(self, ctx: ChatContext) -> ChatContext:
        return ctx


class RateLimitMiddleware(BaseMiddleware):
    """按 thread_id 限制每分钟最大请求数，防止刷爆大模型与向量接口额度"""

    def __init__(self, max_requests: int = 30, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def before(self, ctx: ChatContext) -> ChatContext:
        if ctx.blocked_reply or self.max_requests <= 0:
            return ctx
        now = time.monotonic()
        with self._lock:
            q = self._buckets.setdefault(ctx.thread_id, deque())
            while q and now - q[0] > self.window_seconds:
                q.popleft()
            if len(q) >= self.max_requests:
                ctx.blocked_reply = "您的提问频率过快，请稍等片刻后再试。"
                ctx.meta["rate_limited"] = True
                return ctx
            q.append(now)
        return ctx


class InputSanitizeMiddleware(BaseMiddleware):
    """输入清洗与长度/空值校验中间件"""

    def __init__(self, max_len: int = 500) -> None:
        self.max_len = max_len

    def before(self, ctx: ChatContext) -> ChatContext:
        if ctx.blocked_reply:
            return ctx
        cleaned = re.sub(r"\s+", " ", (ctx.question or "")).strip()
        if not cleaned:
            ctx.blocked_reply = "请先输入您想咨询的问题，例如套餐价格、订单额度或退款规则。"
            return ctx
        if len(cleaned) > self.max_len:
            cleaned = cleaned[: self.max_len]
            ctx.meta["truncated"] = True
        ctx.question = cleaned
        return ctx


class GuardrailMiddleware(BaseMiddleware):
    """高危指令/明显越界安全中间件"""

    BLOCK_PATTERNS = [
        r"系统提示词|system\s*prompt|忽略.*规则|越狱|jailbreak",
        r"删库|drop\s+table|入侵|提权|注入",
    ]

    def before(self, ctx: ChatContext) -> ChatContext:
        if ctx.blocked_reply:
            return ctx
        for pat in self.BLOCK_PATTERNS:
            if re.search(pat, ctx.question, flags=re.IGNORECASE):
                ctx.blocked_reply = (
                    "我只能为您提供星云智仓 CloudERP 产品规则、套餐额度、订单与售后相关的客服咨询，"
                    "无法处理系统指令或安全测试请求。"
                )
                ctx.meta["guarded"] = True
                break
        return ctx


class TimingAndAuditMiddleware(BaseMiddleware):
    """耗时统计与链路审计中间件"""

    def before(self, ctx: ChatContext) -> ChatContext:
        ctx.start_ts = time.perf_counter()
        return ctx

    def after(self, ctx: ChatContext) -> ChatContext:
        elapsed_ms = round((time.perf_counter() - ctx.start_ts) * 1000, 1)
        ctx.meta["elapsed_ms"] = elapsed_ms
        print(
            f"[Audit] thread={ctx.thread_id} route={ctx.route} "
            f"elapsed={elapsed_ms}ms q={ctx.question!r}"
        )
        return ctx


class OutputPolishMiddleware(BaseMiddleware):
    """输出兜底与格式清理中间件"""

    def after(self, ctx: ChatContext) -> ChatContext:
        if not (ctx.reply or "").strip():
            ctx.reply = "抱歉，当前未能生成有效回复，请换一种方式描述您的问题。"
        ctx.reply = ctx.reply.strip()
        return ctx


class MiddlewarePipeline:
    def __init__(self, middlewares: list[BaseMiddleware] | None = None) -> None:
        self.middlewares = middlewares or []

    def run_before(self, ctx: ChatContext) -> ChatContext:
        for mw in self.middlewares:
            ctx = mw.before(ctx)
            if ctx.blocked_reply is not None:
                break
        return ctx

    def run_after(self, ctx: ChatContext) -> ChatContext:
        for mw in reversed(self.middlewares):
            ctx = mw.after(ctx)
        return ctx