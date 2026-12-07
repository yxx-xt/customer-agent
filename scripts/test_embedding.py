import asyncio
import os
import time
from app.config import settings
from app.rag.retriever import rag_retriever


def _mask(key: str) -> str:
    if not key:
        return "<未配置>"
    if len(key) <= 8:
        return "***"
    return f"{key[:4]}...{key[-4:]}"


async def main() -> None:
    has_timeout = False
    print("========== 1. 当前 Embedding 与网络环境配置 ==========")
    emb_cls = type(rag_retriever.embeddings).__name__
    print(f"Embeddings 实现类 : {emb_cls}")
    print(f"EMBED_MODEL_NAME  : {settings.embed_model_name}")
    print(f"EMBED_DIM         : {settings.embed_dim}")
    print(f"GOOGLE_API_KEY    : {_mask(settings.google_api_key)}")
    print(f"ZHIPUAI_API_KEY   : {_mask(settings.zhipuai_api_key)}")
    print(f"HTTP_PROXY        : {os.environ.get('HTTP_PROXY') or os.environ.get('http_proxy') or '<无>'}")
    print(f"HTTPS_PROXY       : {os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy') or '<无>'}")
    print(f"NO_PROXY          : {os.environ.get('NO_PROXY') or os.environ.get('no_proxy') or '<无>'}")

    # 2. 实时调用 Embedding API（绕过 SQLite 缓存，强制 12 秒超时）
    print("\n========== 2. 实时调用 Embedding API（绕过本地缓存） ==========")
    test_text = f"连通性探针_{int(time.time())}"
    t0 = time.perf_counter()
    try:
        vec = await asyncio.wait_for(
            asyncio.to_thread(rag_retriever.embeddings.embed_query, test_text),
            timeout=12.0,
        )
        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        print(f"[PASS] Embedding 正常！耗时: {elapsed}ms | 返回维度: {len(vec)} (配置维度: {settings.embed_dim})")
        if len(vec) != settings.embed_dim:
            print(f"[WARN] 返回维度 {len(vec)} 与配置 EMBED_DIM={settings.embed_dim} 不一致，检索会报错！")
    except asyncio.TimeoutError:
        has_timeout = True
        print("[FAIL] Embedding 请求超过 12 秒未响应（已挂起）！")
        print("       -> 原因：代理节点断开/未开启 TUN，或 gRPC 协议未走代理导致无限建连。")
    except Exception as exc:
        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        print(f"[FAIL] Embedding 接口报错 ({elapsed}ms): {type(exc).__name__}: {exc}")

    # 3. 顺带排查 Milvus 向量库是否存活（10 秒超时）
    print("\n========== 3. 排查 Milvus 向量库连通性 ==========")
    t1 = time.perf_counter()
    try:
        exists = await asyncio.wait_for(
            asyncio.to_thread(rag_retriever.client.has_collection, settings.milvus_collection_name),
            timeout=10.0,
        )
        elapsed = round((time.perf_counter() - t1) * 1000, 1)
        print(f"[PASS] Milvus 连接正常 ({elapsed}ms) | 集合 '{settings.milvus_collection_name}' 存在: {exists}")
    except asyncio.TimeoutError:
        has_timeout = True
        print(f"[FAIL] Milvus ({settings.milvus_uri}) 连接超过 10 秒超时！请检查 Docker Milvus 容器状态。")
    except Exception as exc:
        elapsed = round((time.perf_counter() - t1) * 1000, 1)
        print(f"[FAIL] Milvus 报错 ({elapsed}ms): {type(exc).__name__}: {exc}")

    if has_timeout:
        print("\n检测到后台网络线程阻塞，已强制退出诊断进程。")
        os._exit(1)


if __name__ == "__main__":
    asyncio.run(main())