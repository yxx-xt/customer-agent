from dataclasses import dataclass, field
import time
from typing import Any, Literal
import uuid

RequestStatus = Literal["running", "blocked", "success", "error", "cancelled"]


@dataclass
class ChatContext:
    """贯穿整个请求生命周期的共享数据中心"""

    question: str
    thread_id: str
    user_id: str | None = None
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])

    # 原始输入与状态追踪
    raw_question: str = ""
    status: RequestStatus = "running"
    route: str = "unknown"

    # 前置拦截信息
    blocked_reason: str | None = None
    blocked_reply: str | None = None

    # 业务输入/输出与流式状态
    history_messages: list[dict[str, Any]] = field(default_factory=list)
    rewritten_question: str | None = None
    reply: str = ""
    sources: list[dict[str, Any]] = field(default_factory=list)
    emitted_chars: int = 0
    meta_sent: bool = False

    # 持久化元数据标记（供统一落库阶段读取）
    user_persist_meta: dict[str, Any] | None = None
    assistant_persist_meta: dict[str, Any] = field(default_factory=dict)

    # 内部异常详情与清理状态（仅用于后端审计）
    error_type: str | None = None
    error_detail: str | None = None
    public_error_code: str | None = None
    public_error_message: str | None = None
    cleanup_failed: bool = False

    # 精细化时间锚点（统一使用 e2e_ttft_ms 与 llm_ttft_ms）
    started_at: float = field(default_factory=time.perf_counter)
    model_started_at: float | None = None
    first_token_at: float | None = None
    timings: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.thread_id or not self.thread_id.strip():
            raise ValueError("thread_id 不能为空，必须由调用方或 API 层显式传入")
        self.thread_id = self.thread_id.strip()

        if self.user_id is not None:
            self.user_id = self.user_id.strip() or None

        if not self.raw_question:
            self.raw_question = self.question

    @property
    def is_blocked(self) -> bool:
        return self.blocked_reply is not None or self.status == "blocked"

    @property
    def has_streamed_to_client(self) -> bool:
        """是否已向前端推送过至少 1 个可见字符"""
        return self.emitted_chars > 0

    def set_blocked(self, reason: str, reply: str) -> None:
        self.status = "blocked"
        self.route = "blocked"
        self.blocked_reason = reason
        self.blocked_reply = reply
        self.reply = reply

    def set_error(
        self,
        exc: BaseException,
        public_code: str = "INTERNAL_ERROR",
        public_message: str = "系统服务暂时异常，请稍后重试。",
    ) -> None:
        self.status = "error"
        self.error_type = type(exc).__name__
        self.error_detail = str(exc)
        self.public_error_code = public_code
        self.public_error_message = public_message
        self.meta["error_code"] = public_code

    def set_cancelled(self) -> None:
        self.status = "cancelled"

    def mark_model_start(self) -> None:
        """记录主回答模型开始调用的时间戳"""
        self.model_started_at = time.perf_counter()

    def mark_first_token(self) -> None:
        """记录首个可见 Token 到达时间，统一写入 e2e_ttft_ms 与 llm_ttft_ms"""
        if self.first_token_at is None:
            self.first_token_at = time.perf_counter()
            self.timings["e2e_ttft_ms"] = round(
                (self.first_token_at - self.started_at) * 1000, 1
            )
            if self.model_started_at is not None:
                self.timings["llm_ttft_ms"] = round(
                    (self.first_token_at - self.model_started_at) * 1000, 1
                )

    def record_stage(self, stage_name: str, elapsed_ms: float) -> None:
        self.timings[f"{stage_name}_ms"] = round(elapsed_ms, 1)