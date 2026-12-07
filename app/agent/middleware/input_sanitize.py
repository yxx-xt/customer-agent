import re
from app.agent.middleware.base import BaseMiddleware
from app.agent.middleware.context import ChatContext


class InputSanitizeMiddleware(BaseMiddleware):
    """输入清洗中间件：保留 raw_question 用于审计，清洗控制字符与多余空白"""

    name = "input_sanitize"

    def __init__(self, max_len: int = 500) -> None:
        self.max_len = max_len

    async def before(self, ctx: ChatContext) -> None:
        ctx.raw_question = ctx.question
        # 去除不可见控制字符并折叠连续空白
        cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", ctx.question)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        if not cleaned:
            ctx.set_blocked(
                reason="empty_input",
                reply="请输入您想咨询的问题。",
            )
            return

        if len(cleaned) > self.max_len:
            ctx.meta["input_length"] = len(cleaned)
            ctx.set_blocked(
                reason="input_too_long",
                reply=f"您的问题过长（当前 {len(cleaned)} 字），请精简至 {self.max_len} 字以内。",
            )
            return

        ctx.question = cleaned