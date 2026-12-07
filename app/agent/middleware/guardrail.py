import re
from app.agent.middleware.base import BaseMiddleware
from app.agent.middleware.context import ChatContext


class GuardrailMiddleware(BaseMiddleware):
    """规则安全护栏：拦截提示词注入与恶意破坏，避免误杀正常 ERP 业务咨询"""

    name = "guardrail"

    _INJECTION_PATTERNS = (
        re.compile(r"ignore\s+(all\s+)?(previous|above)\s+instructions", re.IGNORECASE),
        re.compile(r"(忽略|无视|覆盖)(以上|之前|所有)(指令|规则|设定|限制)"),
        re.compile(r"(输出|打印|泄露|显示)(你的)?(系统提示词|system\s*prompt|初始设定)", re.IGNORECASE),
        re.compile(r"(drop\s+table|union\s+select|;\s*delete\s+from)", re.IGNORECASE),
    )

    async def before(self, ctx: ChatContext) -> None:
        q = ctx.question
        for pattern in self._INJECTION_PATTERNS:
            if pattern.search(q):
                ctx.meta["guardrail_pattern"] = pattern.pattern
                ctx.set_blocked(
                    reason="guardrail_violation",
                    reply="抱歉，我只能协助解答星云智仓（CloudERP）的产品套餐、订单额度、数据与售后等业务咨询。",
                )
                return