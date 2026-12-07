import asyncio
import logging
from typing import Literal, Sequence
from app.agent.middleware.base import BaseMiddleware
from app.agent.middleware.context import ChatContext

logger = logging.getLogger(__name__)

TerminalEvent = Literal["error", "cancel"]


class PipelineExecution:
    """单次请求的生命周期执行器（并发隔离 + 阶段防重入 + 可恢复清理状态机）"""

    def __init__(self, middlewares: Sequence[BaseMiddleware], ctx: ChatContext) -> None:
        self._middlewares = list(middlewares)
        self.ctx = ctx
        self._entered: list[BaseMiddleware] = []

        # 阶段防重入与终态互斥控制
        self._request_started: bool = False
        self._before_started: bool = False
        self._after_started: bool = False
        self._terminal_event: TerminalEvent | None = None

        # 区分「清理正在执行」与「清理已经完成」，并按实例记录已完成的清理钩子
        self._finishing: bool = False
        self._finished: bool = False
        self._finished_mw_ids: set[int] = set()

    async def _run_terminal_hooks(
        self,
        hook_name: Literal["on_error", "on_cancel"],
        exc: Exception | None = None,
    ) -> None:
        """逆序执行终态回调（on_error / on_cancel），隔离单个中间件异常与二次取消"""
        pending_base_exc: BaseException | None = None

        for mw in reversed(self._entered):
            try:
                if hook_name == "on_error" and exc is not None:
                    await mw.on_error(self.ctx, exc)
                elif hook_name == "on_cancel":
                    await mw.on_cancel(self.ctx)
            except (asyncio.CancelledError, GeneratorExit) as cancel_exc:
                logger.warning(
                    "Middleware %s cancelled during %s, continuing remaining hooks",
                    mw.name,
                    hook_name,
                )
                if pending_base_exc is None:
                    pending_base_exc = cancel_exc
            except BaseException as hook_exc:
                logger.exception("Middleware %s failed in %s", mw.name, hook_name)
                if not isinstance(hook_exc, Exception) and pending_base_exc is None:
                    pending_base_exc = hook_exc

        if pending_base_exc is not None:
            raise pending_base_exc

    async def run_on_request(self) -> ChatContext:
        if self._request_started:
            return self.ctx
        self._request_started = True

        for mw in self._middlewares:
            # 先登记再执行：若 on_request 中途初始化失败，on_finish 仍可释放其已申请的局部资源
            self._entered.append(mw)
            await mw.on_request(self.ctx)
        return self.ctx

    async def run_before(self) -> ChatContext:
        if self._before_started:
            return self.ctx
        self._before_started = True

        for mw in self._entered:
            await mw.before(self.ctx)
            if self.ctx.is_blocked:
                break
        return self.ctx

    async def run_after(self) -> ChatContext:
        if self._after_started:
            return self.ctx
        if (
            self.ctx.is_blocked
            or self._terminal_event is not None
            or self.ctx.status in ("error", "cancelled")
        ):
            return self.ctx

        self._after_started = True
        # 仅在所有 after() 钩子无异常完成后才收敛为 success，避免校验抛错时状态误判
        for mw in reversed(self._entered):
            await mw.after(self.ctx)

        if self.ctx.status == "running":
            self.ctx.status = "success"
        return self.ctx

    async def run_error(
        self,
        exc: Exception,
        public_code: str = "INTERNAL_ERROR",
        public_message: str = "系统服务暂时异常，请稍后重试。",
    ) -> ChatContext:
        if self._terminal_event is not None:
            return self.ctx
        self._terminal_event = "error"

        self.ctx.set_error(
            exc,
            public_code=public_code,
            public_message=public_message,
        )
        await self._run_terminal_hooks("on_error", exc=exc)
        return self.ctx

    async def run_cancel(self) -> ChatContext:
        if self._terminal_event is not None:
            return self.ctx
        self._terminal_event = "cancel"

        self.ctx.set_cancelled()
        await self._run_terminal_hooks("on_cancel")
        return self.ctx

    async def run_finish(self) -> ChatContext:
        """幂等终结钩子：区分清理中与清理完成；若清理中途被取消，后续重入可继续清理剩余中间件"""
        if self._finished or self._finishing:
            return self.ctx

        self._finishing = True
        pending_cancel_exc: BaseException | None = None

        try:
            for mw in reversed(self._entered):
                mw_id = id(mw)
                if mw_id in self._finished_mw_ids:
                    continue

                try:
                    await mw.on_finish(self.ctx)
                    self._finished_mw_ids.add(mw_id)
                except (asyncio.CancelledError, GeneratorExit) as cancel_exc:
                    # 清理阶段遭遇取消：不标记当前中间件完成，记录取消异常并继续尝试清理其余中间件
                    logger.warning(
                        "Middleware %s cancelled during on_finish, continuing remaining cleanups",
                        mw.name,
                    )
                    if pending_cancel_exc is None:
                        pending_cancel_exc = cancel_exc
                except BaseException as hook_exc:
                    # 单个中间件清理失败：明确记录失败状态（防止状态不明确），并继续清理其余中间件
                    logger.exception("Middleware %s failed in on_finish", mw.name)
                    self.ctx.cleanup_failed = True
                    errors = self.ctx.meta.setdefault("finish_errors", [])
                    errors.append(
                        {
                            "middleware": mw.name,
                            "error_type": type(hook_exc).__name__,
                            "detail": str(hook_exc),
                        }
                    )
                    if not isinstance(hook_exc, Exception) and pending_cancel_exc is None:
                        pending_cancel_exc = hook_exc
        finally:
            self._finishing = False
            # 只有未因取消中断整轮清理时，才将 _finished 置为 True；若被取消则允许外层 finally 重入补清
            if pending_cancel_exc is None:
                self._finished = True

        if pending_cancel_exc is not None:
            raise pending_cancel_exc

        return self.ctx


class MiddlewarePipeline:
    """中间件管线工厂"""

    def __init__(self, middlewares: Sequence[BaseMiddleware]) -> None:
        self.middlewares = list(middlewares)

    def start(self, ctx: ChatContext) -> PipelineExecution:
        return PipelineExecution(self.middlewares, ctx)