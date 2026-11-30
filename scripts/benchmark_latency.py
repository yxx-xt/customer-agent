from app.agent.service import agent_service
from app.db.postgres import postgres_store


def run_benchmark() -> None:
    tid = "__bench_latency__"
    postgres_store.init_tables()
    agent_service.clear_history(tid)

    test_cases = [
        ("场景1：首轮独立提问（不触发改写）", "专业版一年多少钱？包含多少订单额度？"),
        ("场景2：相同问题再次提问（验证 Embedding 缓存）", "专业版一年多少钱？包含多少订单额度？"),
        ("场景3：多轮指代追问（触发意图改写 + 主模型两次 LLM）", "它支持按月购买吗？"),
    ]

    for title, q in test_cases:
        print(f"\n================ {title} ================")
        res = agent_service.chat(question=q, thread_id=tid)
        print(f"改写结果: {res.get('rewritten_question')}")
        print(f"回复长度: {len(res.get('reply', ''))} 字")

    agent_service.clear_history(tid)


if __name__ == "__main__":
    run_benchmark()