from app.agent.middleware.context import ChatContext


class BaseMiddleware:
    """统一的聊天中间件生命周期基类"""

    name: str = "base_middleware"

    async def on_request(self, ctx: ChatContext) -> None:
        pass

    async def before(self, ctx: ChatContext) -> None:
        pass

    async def after(self, ctx: ChatContext) -> None:
        pass

    async def on_error(self, ctx: ChatContext, exc: Exception) -> None:
        pass

    async def on_cancel(self, ctx: ChatContext) -> None:
        pass

    async def on_finish(self, ctx: ChatContext) -> None:
        pass