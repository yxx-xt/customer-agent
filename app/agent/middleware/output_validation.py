from app.agent.middleware.base import BaseMiddleware
from app.agent.middleware.context import ChatContext


class OutputValidationMiddleware(BaseMiddleware):
    """正常生成结束后的输出校验中间件（兼容流式空回复替换与流式文本一致性）"""

    name = "output_validation"

    EMPTY_FALLBACK_REPLY = (
        "抱歉，系统暂时未能生成有效回复，请稍后重试或换一种方式描述您的问题。"
    )

    async def after(self, ctx: ChatContext) -> None:
        is_blank = not ctx.reply or not ctx.reply.strip()

        # 1. 空回复替换（涵盖“非流式空输出”以及“流式阶段模型返回 0 字符，尚未向前端推送增量”）
        if is_blank and not ctx.has_streamed_to_client:
            ctx.reply = self.EMPTY_FALLBACK_REPLY
            ctx.meta["empty_reply_fallback"] = True
            ctx.meta["output_validated"] = True
            ctx.meta["output_length"] = len(ctx.reply)
            return

        # 2. 流式已推送内容：严禁静默修改 ctx.reply，仅做只读审计标记，保证前后端与数据库一致
        if ctx.has_streamed_to_client:
            ctx.meta["output_validated"] = True
            ctx.meta["output_length"] = len(ctx.reply)
            return

        # 3. 非流式单次响应（尚未发送前端）：安全规范化首尾空白
        ctx.reply = ctx.reply.strip()
        ctx.meta["output_validated"] = True
        ctx.meta["output_length"] = len(ctx.reply)