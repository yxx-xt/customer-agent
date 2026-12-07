from dataclasses import dataclass, field
import re
import time
from typing import Any
from app.config import settings
from app.rag.retriever import LocalBM25Index, rag_retriever


@dataclass
class KBEvalCase:
    case_id: str
    question: str
    expected_chunk_id: Any = None
    expected_keywords: list[str] = field(default_factory=list)
    source_preview: str = ""
    is_negative: bool = False


# 域外负样本（用于测试知识库边界，标定拒答阈值下限）
OOD_NEGATIVE_CASES: list[KBEvalCase] = [
    KBEvalCase(
        case_id="OOD-01",
        question="今天北京和上海的天气怎么样？",
        is_negative=True,
    ),
    KBEvalCase(
        case_id="OOD-02",
        question="帮我用 Python 写一段快速排序算法",
        is_negative=True,
    ),
    KBEvalCase(
        case_id="OOD-03",
        question="如何制作红烧肉和糖醋排骨？",
        is_negative=True,
    ),
    KBEvalCase(
        case_id="OOD-04",
        question="推荐几款性价比高的机械键盘和显示器",
        is_negative=True,
    ),
    KBEvalCase(
        case_id="OOD-05",
        question="地球到月球的平均距离是多少公里？",
        is_negative=True,
    ),
]

_STOPWORDS = {
    "什么", "怎么", "如何", "可以", "是否", "支持", "需要", "进行", "相关", "以及",
    "或者", "如果", "超过", "之后", "之前", "免费", "提供", "包括", "主要", "具体",
    "规则", "说明", "问题", "服务", "系统", "平台", "用户", "客户", "我们", "你们",
}


def build_cases_from_kb(chunks: list[dict[str, Any]], max_cases: int = 25) -> list[KBEvalCase]:
    """直接基于 Milvus 知识库中的真实切片自动生成检索召回测试用例"""
    if not chunks:
        return []

    doc_tokens_list: list[list[str]] = []
    df_map: dict[str, int] = {}
    for ch in chunks:
        raw = f"{ch.get('section', '')} {ch.get('title', '')} {ch.get('text', '')}"
        toks = [
            t for t in LocalBM25Index.tokenize(raw)
            if len(t) >= 2 and t not in _STOPWORDS
        ]
        doc_tokens_list.append(toks)
        for unique_t in set(toks):
            df_map[unique_t] = df_map.get(unique_t, 0) + 1

    step = max(1, len(chunks) // max_cases)
    sampled_indices = list(range(0, len(chunks), step))[:max_cases]

    cases: list[KBEvalCase] = []
    for idx in sampled_indices:
        ch = chunks[idx]
        cid = ch.get("chunk_id", ch.get("id"))
        section = str(ch.get("section") or "").strip()
        title = str(ch.get("title") or "").strip()
        text = str(ch.get("text") or "").strip()

        toks = doc_tokens_list[idx]
        ranked_toks = sorted(
            set(toks),
            key=lambda t: (df_map.get(t, 999), -len(t)),
        )
        key_terms = ranked_toks[:3]

        num_terms = re.findall(r"\d+(?:\.\d+)?\s*(?:元|天|个|次|单|条|%|折|小时|分钟|年|月)", text)
        expected_kws = list(dict.fromkeys([*key_terms[:2], *(n.replace(" ", "") for n in num_terms[:1])]))

        topic = title or section or (key_terms[0] if key_terms else "该业务")
        detail = "、".join(key_terms[1:3]) if len(key_terms) > 1 else (num_terms[0] if num_terms else "")
        if detail:
            question = f"请问关于{topic}，{detail}的具体规则是什么？"
        else:
            question = f"请介绍一下{topic}的具体内容和规则"

        preview = (title or text[:28]).replace("\n", " ")
        cases.append(
            KBEvalCase(
                case_id=f"KB-{len(cases) + 1:02d}",
                question=question,
                expected_chunk_id=cid,
                expected_keywords=expected_kws,
                source_preview=preview,
            )
        )

    return cases


def run_evaluation() -> None:
    print("正在预热检索引擎（Milvus + 本地 BM25 + GPU 底层直连 Reranker）...")
    warmup_info = rag_retriever.warmup()
    print(f"预热状态: {warmup_info}\n")

    if not warmup_info.get("milvus_ready"):
        print("[错误] Milvus 知识库集合不存在，请先运行知识库入库脚本。")
        return
    if not warmup_info.get("reranker_ready"):
        print("[警告] 本地 FlagReranker 未加载成功，当前为 RRF 降级模式，分数阈值不具参考性！")

    kb_info = rag_retriever.inspect_collection(limit=500)
    chunks = kb_info.get("chunks", [])
    print(f"当前知识库切片总数: {kb_info.get('row_count', len(chunks))} 条")

    pos_cases = build_cases_from_kb(chunks, max_cases=25)
    if not pos_cases:
        print("[错误] 知识库切片为空，无法生成评测用例。")
        return

    final_k = int(getattr(settings, "rag_final_top_k", 4))
    recall_k = int(getattr(settings, "rag_recall_top_k", 4))

    all_cases = pos_cases + OOD_NEGATIVE_CASES
    print(
        f"已生成 {len(pos_cases)} 条切片召回用例 + {len(OOD_NEGATIVE_CASES)} 条域外拒答用例 "
        f"(同步线上参数: recall_top_k={recall_k}, final_top_k={final_k})\n"
    )
    print("=" * 88)

    hit_at_1 = 0
    hit_at_3 = 0
    hit_at_final = 0
    mrr_sum = 0.0
    bm25_rescued_count = 0

    pos_target_scores: list[float] = []
    ood_top1_scores: list[float] = []
    latencies: list[dict[str, float]] = []

    for case in all_cases:
        t0 = time.perf_counter()
        hits = rag_retriever.retrieve(case.question, k=final_k, recall_top_k=recall_k)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        metrics = rag_retriever.get_last_metrics()
        latencies.append(
            {
                "total": elapsed_ms,
                "bm25": float(metrics.get("bm25_ms", 0.0)),
                "rerank": float(metrics.get("rerank_ms", 0.0)),
                "candidates": float(metrics.get("merged_candidates", 0)),
            }
        )

        top1_s = float(hits[0]["score"]) if hits else 0.0

        if case.is_negative:
            ood_top1_scores.append(top1_s)
            print(
                f"[{case.case_id}] (域外负样本) 提问='{case.question}'\n"
                f"   -> Top1精排分: {top1_s:.4f} | 候选: {metrics.get('merged_candidates')}条 | "
                f"耗时: {elapsed_ms}ms (BM25:{metrics.get('bm25_ms')}ms, Rerank:{metrics.get('rerank_ms')}ms)"
            )
            continue

        rank_found: int | None = None
        target_score = 0.0

        for idx, h in enumerate(hits, 1):
            if idx <= final_k and h.get("recall_channels") == ["bm25"]:
                bm25_rescued_count += 1
            if h.get("chunk_id") == case.expected_chunk_id:
                rank_found = idx
                target_score = float(h.get("score", 0.0))
                break

        if rank_found is not None:
            pos_target_scores.append(target_score)
            mrr_sum += 1.0 / rank_found
            if rank_found == 1:
                hit_at_1 += 1
            if rank_found <= 3:
                hit_at_3 += 1
            if rank_found <= final_k:
                hit_at_final += 1
        else:
            pos_target_scores.append(0.0)

        tag = f"HIT@{rank_found}" if rank_found else "MISS"
        print(
            f"[{case.case_id}] [{tag:<5}] 目标切片#{case.expected_chunk_id}({case.source_preview})\n"
            f"   -> 目标精排分={target_score:.4f} | 候选={metrics.get('merged_candidates')}条 | "
            f"Rerank={metrics.get('rerank_ms')}ms | 总耗时={elapsed_ms}ms"
        )

    n_pos = len(pos_cases)
    n_ood = len(ood_top1_scores)
    avg_total = round(sum(x["total"] for x in latencies) / len(latencies), 1)
    avg_bm25 = round(sum(x["bm25"] for x in latencies) / len(latencies), 1)
    avg_rerank = round(sum(x["rerank"] for x in latencies) / len(latencies), 1)
    avg_cands = round(sum(x["candidates"] for x in latencies) / len(latencies), 1)

    print("\n" + "=" * 88)
    print("一、 纯知识库检索召回率与延迟汇总")
    print("=" * 88)
    print(
        f"1. 目标切片召回率: Hit@1 = {hit_at_1}/{n_pos} ({hit_at_1/n_pos*100:.1f}%) | "
        f"Hit@3 = {hit_at_3}/{n_pos} ({hit_at_3/n_pos*100:.1f}%) | "
        f"Hit@{final_k} = {hit_at_final}/{n_pos} ({hit_at_final/n_pos*100:.1f}%)"
    )
    print(f"2. 平均倒数排名 (MRR@{final_k}): {mrr_sum / n_pos:.4f}")
    print(f"3. BM25 独家捞回并进入 Top-{final_k} 的切片累计: {bm25_rescued_count} 次")
    print(
        f"4. 端到端检索平均耗时: {avg_total}ms "
        f"(平均候选: {avg_cands}条 | 本地 BM25: {avg_bm25}ms | GPU 底层直连 Rerank: {avg_rerank}ms)"
    )

    print("\n" + "=" * 88)
    print("二、 SCORE_THRESHOLD 阈值标定表（平衡正向放行与域外拒答）")
    print("=" * 88)
    print(f"{'阈值(threshold)':<16} | {'正向切片保留率':<15} | {'域外无关拦截率':<15} | {'综合平衡分':<10}")
    print("-" * 88)

    best_th = 0.45
    best_score = -1.0
    for step in range(5, 85, 5):
        th = round(step / 100.0, 2)
        pos_keep = sum(1 for s in pos_target_scores if s >= th) / n_pos
        ood_block = sum(1 for s in ood_top1_scores if s < th) / n_ood
        combined = 0.55 * pos_keep + 0.45 * ood_block
        if combined > best_score:
            best_score = combined
            best_th = th
        print(f"{th:<16.2f} | {pos_keep*100:>13.1f}% | {ood_block*100:>13.1f}% | {combined*100:>8.1f}%")

    valid_pos_scores = [s for s in pos_target_scores if s > 0]
    min_pos = min(valid_pos_scores) if valid_pos_scores else 0.0
    max_ood = max(ood_top1_scores) if ood_top1_scores else 0.0

    print("-" * 88)
    print(f"当前 .env 配置 settings.score_threshold = {settings.score_threshold}")
    print(f"正向命中切片最低精排分: {min_pos:.4f} | 域外负样本最高精排分: {max_ood:.4f}")
    print(f"推荐配置值: SCORE_THRESHOLD={best_th:.2f} (综合得分 {best_score*100:.1f}%)")
    print("=" * 88)


if __name__ == "__main__":
    run_evaluation()