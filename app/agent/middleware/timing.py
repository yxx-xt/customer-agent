import time
from app.agent.middleware.base import BaseMiddleware
from app.agent.middleware.context import ChatContext


class TimingMiddleware(BaseMiddleware):
    """全生命周期耗时统计中间件（统一写入 e2e_ttft_ms 与 total_ms）"""

    name = "timing"

    async def on_request(self, ctx: ChatContext) -> None:
        ctx.started_at = time.perf_counter()
        ctx.model_started_at = None
        ctx.first_token_at = None
        ctx.timings.clear()

    async def on_finish(self, ctx: ChatContext) -> None:
        total_ms = round((time.perf_counter() - ctx.started_at) * 1000, 1)
        ctx.timings["total_ms"] = total_ms
        if "e2e_ttft_ms" not in ctx.timings:
            ctx.timings["e2e_ttft_ms"] = total_ms
        ctx.timings["status"] = ctx.status