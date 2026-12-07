import logging
from app.agent.middleware.base import BaseMiddleware
from app.agent.middleware.context import ChatContext

logger = logging.getLogger(__name__)


class AuditMiddleware(BaseMiddleware):
    """终态审计中间件（读取统一 TTFT 口径与清理状态，输出唯一审计日志）"""

    name = "audit"

    async def on_finish(self, ctx: ChatContext) -> None:
        total_ms = ctx.timings.get("total_ms", 0.0)
        business_ms = ctx.timings.get("business_ms", 0.0)
        e2e_ttft = ctx.timings.get("e2e_ttft_ms", total_ms)
        llm_ttft = ctx.timings.get("llm_ttft_ms")
        llm_ttft_str = f"{llm_ttft}ms" if llm_ttft is not None else "-"
        cache_tag = "HIT" if ctx.timings.get("embed_cache_hit") else "MISS"
        rw_flag = bool(ctx.rewritten_question)
        user_label = ctx.user_id or "anonymous"

        audit_line = (
            f"[Audit] req={ctx.request_id} | user={user_label} | thread={ctx.thread_id} | "
            f"route={ctx.route} | status={ctx.status} | "
            f"e2e_TTFT={e2e_ttft}ms | llm_TTFT={llm_ttft_str} | "
            f"business={business_ms}ms | total={total_ms}ms | raw_q='{ctx.raw_question}'"
        )
        if ctx.blocked_reason:
            audit_line += f" | blocked={ctx.blocked_reason}"
        if ctx.error_type:
            audit_line += (
                f" | error_code={ctx.public_error_code} "
                f"| internal_error={ctx.error_type}: {ctx.error_detail}"
            )
        if ctx.cleanup_failed:
            audit_line += f" | cleanup_failed=True ({ctx.meta.get('finish_errors')})"

        print(audit_line)

        if ctx.route == "rag" and ctx.status == "success":
            print(
                f"  ├─ PG读取: {ctx.timings.get('pg_read_ms', 0.0)}ms | "
                f"意图改写: {ctx.timings.get('rewrite_ms', 0.0)}ms (triggered={rw_flag}, engine={ctx.timings.get('rewrite_engine', '-')})\n"
                f"  ├─ 混合检索: {ctx.timings.get('retrieve_ms', 0.0)}ms "
                f"(Embed: {ctx.timings.get('embed_ms', 0.0)}ms [{cache_tag}] | Milvus: {ctx.timings.get('milvus_ms', 0.0)}ms | "
                f"BM25: {ctx.timings.get('bm25_ms', 0.0)}ms | 去重候选: {ctx.timings.get('merged_candidates', 0)}条 | "
                f"Rerank: {ctx.timings.get('rerank_ms', 0.0)}ms [{ctx.timings.get('rerank_engine', '-')}])\n"
                f"  └─ 主模型生成: {ctx.timings.get('llm_ms', 0.0)}ms (llm_TTFT={llm_ttft_str}) | PG写入: {ctx.timings.get('pg_write_ms', 0.0)}ms"
            )
