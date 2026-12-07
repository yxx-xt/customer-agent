from collections import defaultdict, deque
import time
from app.agent.middleware.base import BaseMiddleware
from app.agent.middleware.context import ChatContext


class RateLimitMiddleware(BaseMiddleware):
    """滑动窗口限流中间件（严格区分已登录 user_id 与匿名会话，不污染身份字段）"""

    name = "rate_limit"

    def __init__(
        self,
        max_requests: int = 30,
        window_seconds: int = 60,
        user_quotas: dict[str, int] | None = None,
        anonymous_max_requests: int | None = None,
    ) -> None:
        self.default_max_requests = max_requests
        self.anonymous_max_requests = (
            anonymous_max_requests
            if anonymous_max_requests is not None
            else max_requests
        )
        self.window_seconds = window_seconds
        self.user_quotas = user_quotas or {}
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    async def before(self, ctx: ChatContext) -> None:
        if ctx.user_id:
            bucket_key = f"user:{ctx.user_id}"
            limit = self.user_quotas.get(ctx.user_id, self.default_max_requests)
        else:
            bucket_key = f"anon_thread:{ctx.thread_id}"
            limit = self.anonymous_max_requests

        now = time.monotonic()
        bucket = self._buckets[bucket_key]

        while bucket and now - bucket[0] > self.window_seconds:
            bucket.popleft()

        if len(bucket) >= limit:
            ctx.meta["rate_limit_key"] = bucket_key
            ctx.meta["rate_limit_quota"] = limit
            ctx.set_blocked(
                reason="rate_limit_exceeded",
                reply="您的提问频率过快，请稍候片刻再试。",
            )
            return

        bucket.append(now)