from array import array
from collections import Counter, OrderedDict
import hashlib
import math
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pymilvus import DataType, MilvusClient
import torch
from app.config import settings

try:
    import jieba  # type: ignore
except ImportError:
    jieba = None

try:
    from FlagEmbedding import FlagReranker  # type: ignore
except ImportError:
    FlagReranker = None

PROJECT_DIR = Path(__file__).resolve().parents[2]
ACCESS_UPDATE_INTERVAL_SECONDS = 3600.0

# ERP 业务专有词典（防止分词器把产品版本与核心业务术语切碎）
DOMAIN_CUSTOM_WORDS = (
    "星云智仓",
    "CloudERP",
    "试用版",
    "基础版",
    "专业版",
    "企业版",
    "私有化部署",
    "阶梯计费",
    "订单额度",
    "绑定店铺",
    "子账号",
    "增购包",
    "作废重开",
)

if jieba is not None:
    for _word in DOMAIN_CUSTOM_WORDS:
        jieba.add_word(_word, freq=20000)


class LocalBM25Index:
    """本地内存 BM25 关键词检索引擎（零 API 费用，专攻精确数字与专有术语）"""

    _ALNUM_CODE_RE = re.compile(r"[a-z0-9]+(?:[-_./][a-z0-9]+)*")
    _CJK_SEQ_RE = re.compile(r"[\u4e00-\u9fff]+")

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._lock = threading.RLock()
        self._docs: list[dict[str, Any]] = []
        self._doc_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._avgdl: float = 0.0
        self._idf: dict[str, float] = {}
        self._ready: bool = False

    @property
    def is_ready(self) -> bool:
        with self._lock:
            return self._ready

    @classmethod
    def tokenize(cls, text: str) -> list[str]:
        if not text:
            return []
        lowered = text.lower()
        tokens: list[str] = []

        # 1. 完整保留英文词、数字、阶梯单价（如 0.05）及规格编号
        tokens.extend(cls._ALNUM_CODE_RE.findall(lowered))

        # 2. 中文片段分词（优先使用 jieba 搜索模式；若未安装则降级为 CJK 双字+单字切分）
        for cjk_seg in cls._CJK_SEQ_RE.findall(lowered):
            if jieba is not None:
                tokens.extend(
                    w.strip() for w in jieba.lcut_for_search(cjk_seg) if w.strip()
                )
            else:
                tokens.extend(list(cjk_seg))
                if len(cjk_seg) >= 2:
                    tokens.extend(
                        cjk_seg[i : i + 2] for i in range(len(cjk_seg) - 1)
                    )
        return tokens

    def build(self, docs: list[dict[str, Any]]) -> int:
        """基于知识库切片列表构建内存倒排索引"""
        doc_freqs: list[Counter[str]] = []
        doc_lens: list[int] = []
        df_counter: Counter[str] = Counter()

        for doc in docs:
            searchable = " ".join(
                str(doc.get(field) or "")
                for field in ("section", "title", "text")
            ).strip()
            tokens = self.tokenize(searchable)
            tf = Counter(tokens)
            doc_freqs.append(tf)
            doc_lens.append(len(tokens))
            for term in tf.keys():
                df_counter[term] += 1

        n_docs = len(docs)
        avgdl = (sum(doc_lens) / n_docs) if n_docs > 0 else 0.0
        idf: dict[str, float] = {}
        for term, df in df_counter.items():
            idf[term] = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)

        with self._lock:
            self._docs = list(docs)
            self._doc_freqs = doc_freqs
            self._doc_lens = doc_lens
            self._avgdl = avgdl
            self._idf = idf
            self._ready = True

        return n_docs

    def search(self, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        q_tokens = self.tokenize(query)
        if not q_tokens:
            return []

        with self._lock:
            if not self._ready or not self._docs:
                return []

            scored: list[tuple[float, int]] = []
            avgdl = self._avgdl or 1.0

            for idx, tf in enumerate(self._doc_freqs):
                dl = self._doc_lens[idx]
                score = 0.0
                for term in q_tokens:
                    if term not in tf:
                        continue
                    idf_val = self._idf.get(term, 0.0)
                    freq = tf[term]
                    denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                    score += idf_val * (freq * (self.k1 + 1.0)) / denom

                if score > 0.0:
                    scored.append((score, idx))

            scored.sort(key=lambda x: x[0], reverse=True)

            results: list[dict[str, Any]] = []
            for rank, (bm25_score, idx) in enumerate(scored[:top_k], 1):
                item = dict(self._docs[idx])
                item["bm25_score"] = round(bm25_score, 4)
                item["bm25_rank"] = rank
                results.append(item)
            return results


class EmbeddingCache:
    """内存 LRU + SQLite 持久化双层向量缓存（按模型名与维度隔离，节流刷新访问时间）"""

    def __init__(
        self,
        db_path: Path,
        max_memory_items: int = 2048,
        max_disk_items: int = 10000,
    ) -> None:
        self.db_path = db_path
        self.max_memory_items = max_memory_items
        self.max_disk_items = max_disk_items
        self._mem: OrderedDict[str, list[float]] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embedding_cache (
                    cache_key TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector BLOB NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_accessed_at REAL DEFAULT 0
                )
                """
            )
            cols = {
                row[1]
                for row in self._conn.execute("PRAGMA table_info(embedding_cache)").fetchall()
            }
            if "last_accessed_at" not in cols:
                self._conn.execute(
                    "ALTER TABLE embedding_cache ADD COLUMN last_accessed_at REAL DEFAULT 0"
                )
                self._conn.execute(
                    "UPDATE embedding_cache SET last_accessed_at = strftime('%s', 'now')"
                )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_embedding_cache_lru ON embedding_cache (last_accessed_at)"
            )
            self._conn.commit()

    @staticmethod
    def _make_key(model_name: str, text: str) -> str:
        norm = text.strip()
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        return f"{model_name}:{digest}"

    @staticmethod
    def _encode(vec: list[float]) -> bytes:
        return array("f", vec).tobytes()

    @staticmethod
    def _decode(blob: bytes) -> list[float]:
        arr = array("f")
        arr.frombytes(blob)
        return arr.tolist()

    def _put_mem(self, key: str, vec: list[float]) -> None:
        if key in self._mem:
            self._mem.move_to_end(key)
        self._mem[key] = vec
        if len(self._mem) > self.max_memory_items:
            self._mem.popitem(last=False)

    def warmup_memory(self, model_name: str, expected_dim: int, limit: int = 512) -> int:
        load_limit = min(limit, self.max_memory_items)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT cache_key, vector FROM embedding_cache
                WHERE model_name = ? AND dim = ?
                ORDER BY last_accessed_at DESC
                LIMIT ?
                """,
                (model_name, expected_dim, load_limit),
            ).fetchall()
            loaded = 0
            for cache_key, blob in reversed(rows):
                vec = self._decode(blob)
                if len(vec) == expected_dim:
                    self._put_mem(cache_key, vec)
                    loaded += 1
            return loaded

    def get(
        self, model_name: str, text: str, expected_dim: int | None = None
    ) -> list[float] | None:
        key = self._make_key(model_name, text)
        now = time.time()
        with self._lock:
            if key in self._mem:
                vec = self._mem[key]
                if expected_dim and len(vec) != expected_dim:
                    del self._mem[key]
                else:
                    self._mem.move_to_end(key)
                    self._hits += 1
                    return vec

            row = self._conn.execute(
                "SELECT vector, dim, last_accessed_at FROM embedding_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if row is not None:
                blob, row_dim, last_acc = row[0], int(row[1]), float(row[2] or 0.0)
                if expected_dim and row_dim != expected_dim:
                    self._misses += 1
                    return None
                vec = self._decode(blob)
                if expected_dim and len(vec) != expected_dim:
                    self._misses += 1
                    return None
                self._put_mem(key, vec)
                if now - last_acc >= ACCESS_UPDATE_INTERVAL_SECONDS:
                    self._conn.execute(
                        "UPDATE embedding_cache SET last_accessed_at = ? WHERE cache_key = ?",
                        (now, key),
                    )
                    self._conn.commit()
                self._hits += 1
                return vec

            self._misses += 1
            return None

    def set_many(self, model_name: str, items: list[tuple[str, list[float]]]) -> None:
        if not items:
            return
        now = time.time()
        rows = []
        with self._lock:
            for text, vec in items:
                key = self._make_key(model_name, text)
                self._put_mem(key, vec)
                rows.append((key, model_name, len(vec), self._encode(vec), now))

            self._conn.executemany(
                """
                INSERT OR REPLACE INTO embedding_cache
                    (cache_key, model_name, dim, vector, last_accessed_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                rows,
            )

            if self.max_disk_items > 0:
                total = self._conn.execute("SELECT COUNT(*) FROM embedding_cache").fetchone()[0]
                overflow = total - self.max_disk_items
                if overflow > 0:
                    self._conn.execute(
                        """
                        DELETE FROM embedding_cache
                        WHERE cache_key IN (
                            SELECT cache_key FROM embedding_cache
                            ORDER BY last_accessed_at ASC
                            LIMIT ?
                        )
                        """,
                        (overflow,),
                    )
            self._conn.commit()

    def clear_cache(self, mode: str = "all") -> dict[str, Any]:
        with self._lock:
            if mode == "stale":
                cutoff = time.time() - 7 * 86400
                cur = self._conn.execute(
                    "DELETE FROM embedding_cache WHERE last_accessed_at < ?",
                    (cutoff,),
                )
                deleted = cur.rowcount
                self._conn.commit()
                self._mem.clear()
            else:
                cur = self._conn.execute("DELETE FROM embedding_cache")
                deleted = cur.rowcount
                self._conn.commit()
                self._mem.clear()
                self._hits = 0
                self._misses = 0

        return {"mode": mode, "deleted": max(int(deleted), 0), "stats": self.stats()}

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total_disk = self._conn.execute(
                "SELECT COUNT(*) FROM embedding_cache"
            ).fetchone()[0]
            return {
                "db_path": str(self.db_path.name),
                "memory_items": len(self._mem),
                "disk_items": total_disk,
                "max_disk_items": self.max_disk_items,
                "hits": self._hits,
                "misses": self._misses,
            }


class RagRetriever:
    """混合检索引擎：语义向量 Top-K + 本地 BM25 Top-K -> 合并去重 -> GPU 底层直连精排"""

    def __init__(self) -> None:
        self._embeddings: GoogleGenerativeAIEmbeddings | None = None
        self._client: MilvusClient | None = None
        self._reranker: Any = None
        self._reranker_lock = threading.Lock()
        self._rerank_device_label: str = "uninitialized"
        self._bm25_lock = threading.Lock()
        self.bm25 = LocalBM25Index()
        self._last_embed: dict[str, Any] = {"embed_ms": 0.0, "cache_hit": False}
        self._last_metrics: dict[str, Any] = {}

        self.recall_top_k: int = int(getattr(settings, "rag_recall_top_k", 4))
        self.default_final_k: int = int(getattr(settings, "rag_final_top_k", 4))
        self.enable_rerank: bool = bool(getattr(settings, "enable_rerank", True))
        self.rerank_model_dir: Path = Path(
            getattr(settings, "rerank_model_dir", str(PROJECT_DIR / "models" / "reranker"))
        )
        self.rerank_use_fp16: bool = bool(getattr(settings, "rerank_use_fp16", True))

        self.cache = EmbeddingCache(
            db_path=PROJECT_DIR / "data" / "embedding_cache.db",
            max_memory_items=2048,
            max_disk_items=10000,
        )

    @property
    def embeddings(self) -> GoogleGenerativeAIEmbeddings:
        if self._embeddings is None:
            if not settings.google_api_key:
                raise RuntimeError("缺少 GOOGLE_API_KEY，请在 .env 中配置")
            self._embeddings = GoogleGenerativeAIEmbeddings(
                model=settings.embed_model_name,
                google_api_key=settings.google_api_key,
                transport="rest",
                request_options={"timeout": 15},
            )
        return self._embeddings

    @property
    def client(self) -> MilvusClient:
        if self._client is None:
            cli = MilvusClient(uri=settings.milvus_uri)
            if settings.milvus_db_name:
                if settings.milvus_db_name not in cli.list_databases():
                    cli.create_database(db_name=settings.milvus_db_name)
                cli.use_database(db_name=settings.milvus_db_name)
            self._client = cli
        return self._client

    def _get_local_reranker(self) -> Any:
        """懒加载本地 FlagReranker 模型（强制绑定 cuda:0 与 FP16 半精度，线程安全单例）"""
        if self._reranker is not None:
            return self._reranker
        if FlagReranker is None or not self.rerank_model_dir.exists():
            return None

        with self._reranker_lock:
            if self._reranker is not None:
                return self._reranker

            use_cuda = torch.cuda.is_available()
            target_device = "cuda:0" if use_cuda else "cpu"
            use_fp16 = bool(self.rerank_use_fp16 and use_cuda)

            try:
                reranker = FlagReranker(
                    str(self.rerank_model_dir),
                    use_fp16=use_fp16,
                    devices=target_device,
                )
            except TypeError:
                try:
                    reranker = FlagReranker(
                        str(self.rerank_model_dir),
                        use_fp16=use_fp16,
                        device=target_device,
                    )
                except TypeError:
                    reranker = FlagReranker(
                        str(self.rerank_model_dir),
                        use_fp16=use_fp16,
                    )

            # 强制校验权重是否真实驻留在 GPU 且为 float16（仅占约 1.09GB 显存）
            actual_dev = target_device
            actual_dtype = "fp16" if use_fp16 else "fp32"
            if hasattr(reranker, "model"):
                first_param = next(reranker.model.parameters())
                if use_cuda and first_param.device.type != "cuda":
                    reranker.model.to(target_device)
                if use_fp16 and first_param.dtype != torch.float16:
                    reranker.model.half()
                reranker.model.eval()

                checked_param = next(reranker.model.parameters())
                actual_dev = str(checked_param.device)
                actual_dtype = (
                    "fp16" if checked_param.dtype == torch.float16 else str(checked_param.dtype)
                )

            self._rerank_device_label = f"{actual_dev}/{actual_dtype}"
            self._reranker = reranker
        return self._reranker

    def _forward_rerank_scores(self, reranker: Any, pairs: list[list[str]], max_length: int = 320) -> list[float]:
        """绕过 FlagReranker.compute_score 外壳，直接调用底层 tokenizer + model 执行 GPU 前向推理"""
        if hasattr(reranker, "tokenizer") and hasattr(reranker, "model"):
            target_dev = next(reranker.model.parameters()).device
            encoded = reranker.tokenizer(
                pairs,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(target_dev)
            with torch.inference_mode():
                logits = reranker.model(**encoded).logits.view(-1)
                return torch.sigmoid(logits).detach().cpu().tolist()

        # 兼容兜底
        with torch.inference_mode():
            raw_scores = reranker.compute_score(
                pairs,
                batch_size=16,
                max_length=max_length,
                normalize=True,
            )
        if isinstance(raw_scores, (int, float)):
            return [float(raw_scores)]
        return [float(s) for s in raw_scores]

    def refresh_bm25_index(self) -> int:
        """从 Milvus 全量同步知识库文本并重建本地 BM25 倒排索引"""
        client = self.client
        col_name = settings.milvus_collection_name
        if not client.has_collection(col_name):
            return self.bm25.build([])

        rows = client.query(
            collection_name=col_name,
            filter="id >= 0",
            output_fields=["id", "chunk_id", "type", "section", "title", "source", "text"],
            limit=10000,
        )
        docs = [
            {
                "chunk_id": r.get("chunk_id", r.get("id")),
                "type": r.get("type", "knowledge"),
                "section": r.get("section", ""),
                "title": r.get("title", ""),
                "source": r.get("source", "knowledge.txt"),
                "text": r.get("text", ""),
            }
            for r in rows
        ]
        return self.bm25.build(docs)

    def _ensure_bm25_ready(self) -> None:
        if self.bm25.is_ready:
            return
        with self._bm25_lock:
            if not self.bm25.is_ready:
                self.refresh_bm25_index()

    def warmup(self) -> dict[str, Any]:
        """FastAPI 启动预热：回填向量缓存、建立 Milvus 连接、构建本地 BM25 并按真实长度预热 GPU 算子"""
        mem_loaded = self.cache.warmup_memory(
            model_name=settings.embed_model_name,
            expected_dim=settings.embed_dim,
            limit=512,
        )
        col_exists = self.client.has_collection(settings.milvus_collection_name)
        bm25_docs = self.refresh_bm25_index() if col_exists else 0

        reranker_ready = False
        if self.enable_rerank and FlagReranker is not None:
            try:
                reranker = self._get_local_reranker()
                if reranker is not None:
                    # 使用贴近真实业务切片长度的 4 对文本预热 CUDA 算子与显存缓存区，消除首条请求冷启动延迟
                    dummy_pairs = [
                        [
                            "试用版与基础版的具体规则区别是什么？",
                            "试用版支持基础手动录单与单店管理，不支持奇门仓储对接及自动化拆合单规则。" * 5,
                        ]
                    ] * 4
                    _ = self._forward_rerank_scores(reranker, dummy_pairs, max_length=320)
                    reranker_ready = True
            except Exception as exc:
                print(f"[Warmup] 本地 FlagReranker 加载失败，将自动降级 RRF: {exc}")

        gpu_info: dict[str, Any] = {}
        if torch.cuda.is_available():
            gpu_info = {
                "gpu_name": torch.cuda.get_device_name(0),
                "gpu_mem_allocated_mb": round(torch.cuda.memory_allocated(0) / 1048576, 1),
            }

        return {
            "memory_warmed": mem_loaded,
            "milvus_ready": col_exists,
            "bm25_docs_indexed": bm25_docs,
            "tokenizer": "jieba" if jieba is not None else "cjk_bigram",
            "reranker_ready": reranker_ready,
            "rerank_model": str(self.rerank_model_dir.name) if reranker_ready else "rrf:local",
            "rerank_runtime": self._rerank_device_label if reranker_ready else "-",
            "recall_top_k": self.recall_top_k,
            "final_top_k": self.default_final_k,
            "score_threshold": getattr(settings, "score_threshold", 0.45),
            **gpu_info,
        }

    def get_last_metrics(self) -> dict[str, Any]:
        return dict(self._last_metrics)

    def embed_query(self, text: str) -> list[float]:
        t0 = time.perf_counter()
        cached = self.cache.get(
            settings.embed_model_name, text, expected_dim=settings.embed_dim
        )
        if cached is not None:
            self._last_embed = {
                "embed_ms": round((time.perf_counter() - t0) * 1000, 1),
                "cache_hit": True,
            }
            return cached

        vec = self.embeddings.embed_query(text)
        self.cache.set_many(settings.embed_model_name, [(text, vec)])
        self._last_embed = {
            "embed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "cache_hit": False,
        }
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        results: list[list[float] | None] = [None] * len(texts)
        missing_map: dict[str, list[int]] = {}

        for idx, text in enumerate(texts):
            cached = self.cache.get(
                settings.embed_model_name, text, expected_dim=settings.embed_dim
            )
            if cached is not None:
                results[idx] = cached
            else:
                norm = text.strip()
                missing_map.setdefault(norm, []).append(idx)

        if missing_map:
            unique_missing = list(missing_map.keys())
            new_vecs = self.embeddings.embed_documents(unique_missing)
            to_save: list[tuple[str, list[float]]] = []

            for norm_text, vec in zip(unique_missing, new_vecs):
                to_save.append((norm_text, vec))
                for idx in missing_map[norm_text]:
                    results[idx] = vec

            self.cache.set_many(settings.embed_model_name, to_save)

        return [vec for vec in results if vec is not None]

    def _dense_search(self, query: str, top_k: int) -> tuple[list[dict[str, Any]], float]:
        query_vec = self.embed_query(query)
        t_search = time.perf_counter()
        res = self.client.search(
            collection_name=settings.milvus_collection_name,
            data=[query_vec],
            limit=top_k,
            output_fields=["chunk_id", "type", "section", "title", "source", "text"],
        )
        milvus_ms = round((time.perf_counter() - t_search) * 1000, 1)

        hits: list[dict[str, Any]] = []
        for rank, item in enumerate((res[0] if res else []), 1):
            entity = item.get("entity", {})
            dense_score = float(item.get("distance", 0.0))
            hits.append(
                {
                    "chunk_id": entity.get("chunk_id", item.get("id")),
                    "type": entity.get("type", "knowledge"),
                    "section": entity.get("section", ""),
                    "title": entity.get("title", ""),
                    "source": entity.get("source", "knowledge.txt"),
                    "text": entity.get("text", ""),
                    "dense_score": round(dense_score, 4),
                    "dense_rank": rank,
                    "score": round(dense_score, 4),
                }
            )
        return hits, milvus_ms

    @staticmethod
    def _merge_and_dedup(
        dense_hits: list[dict[str, Any]],
        bm25_hits: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """合并双路召回结果并按 chunk_id 去重，保留各路命中分数与排名"""
        merged_map: OrderedDict[str, dict[str, Any]] = OrderedDict()

        def _doc_key(doc: dict[str, Any]) -> str:
            cid = doc.get("chunk_id")
            if cid is not None and str(cid) != "":
                return f"cid:{cid}"
            return f"txt:{hashlib.md5(str(doc.get('text', '')).encode('utf-8')).hexdigest()}"

        for doc in dense_hits:
            key = _doc_key(doc)
            entry = dict(doc)
            entry["recall_channels"] = ["dense"]
            merged_map[key] = entry

        for doc in bm25_hits:
            key = _doc_key(doc)
            if key in merged_map:
                existing = merged_map[key]
                existing["bm25_score"] = doc.get("bm25_score", 0.0)
                existing["bm25_rank"] = doc.get("bm25_rank")
                if "bm25" not in existing["recall_channels"]:
                    existing["recall_channels"].append("bm25")
            else:
                entry = dict(doc)
                entry["recall_channels"] = ["bm25"]
                merged_map[key] = entry

        return list(merged_map.values())

    @staticmethod
    def _rrf_fallback_sort(
        candidates: list[dict[str, Any]], top_k: int, rrf_k: int = 60
    ) -> list[dict[str, Any]]:
        """当本地 Reranker 不可用时，基于双路排名的 RRF 倒数融合兜底排序"""
        scored_list: list[tuple[float, dict[str, Any]]] = []
        for item in candidates:
            rrf_score = 0.0
            if "dense_rank" in item:
                rrf_score += 1.0 / (rrf_k + int(item["dense_rank"]))
            if "bm25_rank" in item:
                rrf_score += 1.0 / (rrf_k + int(item["bm25_rank"]))

            doc = dict(item)
            doc["rrf_score"] = round(rrf_score, 5)
            calibrated = max(
                float(doc.get("dense_score", 0.0)),
                min(0.85, rrf_score * 25.0),
            )
            doc["score"] = round(calibrated, 4)
            scored_list.append((rrf_score, doc))

        scored_list.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored_list[:top_k]]

    def _rerank_candidates(
        self, query: str, candidates: list[dict[str, Any]], top_k: int
    ) -> tuple[list[dict[str, Any]], float, str]:
        """使用底层 GPU 前向推理对去重候选片段做交叉精排，异常时平滑降级 RRF"""
        if not candidates:
            return [], 0.0, "-"

        reranker = self._get_local_reranker() if self.enable_rerank else None
        if reranker is None:
            t0 = time.perf_counter()
            ranked = self._rrf_fallback_sort(candidates, top_k=top_k)
            return ranked, round((time.perf_counter() - t0) * 1000, 1), "rrf:local"

        t0 = time.perf_counter()
        pairs = [
            [
                query,
                (
                    f"{c.get('title', '')}\n{c.get('text', '')}".strip()
                    if c.get("title")
                    else str(c.get("text", ""))
                ),
            ]
            for c in candidates
        ]

        try:
            scores = self._forward_rerank_scores(reranker, pairs, max_length=320)

            reranked: list[dict[str, Any]] = []
            for doc_item, rel_score in zip(candidates, scores):
                doc = dict(doc_item)
                doc["rerank_score"] = round(rel_score, 4)
                doc["score"] = round(rel_score, 4)
                reranked.append(doc)

            reranked.sort(key=lambda x: x["score"], reverse=True)
            elapsed = round((time.perf_counter() - t0) * 1000, 1)
            return reranked[:top_k], elapsed, f"local:FlagReranker-Direct({self._rerank_device_label})"

        except Exception as exc:
            print(f"[Rerank Fallback] 本地 GPU 精排异常({exc})，已平滑降级为 RRF 融合排序")
            ranked = self._rrf_fallback_sort(candidates, top_k=top_k)
            elapsed = round((time.perf_counter() - t0) * 1000, 1)
            return ranked, elapsed, "fallback->rrf"

    def retrieve(
        self,
        query: str,
        k: int | None = None,
        recall_top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """四阶段混合检索主入口：
        1. 语义向量召回 Top-K
        2. 本地 BM25 关键词召回 Top-K
        3. 合并去重
        4. GPU 底层直连交叉精排截取 Top-N
        """
        t_total = time.perf_counter()
        final_k = k if k is not None else self.default_final_k
        branch_k = max(recall_top_k or self.recall_top_k, final_k)

        client = self.client
        if not client.has_collection(settings.milvus_collection_name):
            self._last_metrics = {
                "embed_ms": 0.0,
                "cache_hit": False,
                "milvus_ms": 0.0,
                "bm25_ms": 0.0,
                "rerank_ms": 0.0,
                "rerank_engine": "-",
                "dense_hits": 0,
                "bm25_hits": 0,
                "merged_candidates": 0,
                "total_retrieve_ms": round((time.perf_counter() - t_total) * 1000, 1),
            }
            return []

        # 阶段 1：语义向量召回
        dense_hits, milvus_ms = self._dense_search(query, top_k=branch_k)
        embed_info = dict(self._last_embed)

        # 阶段 2：本地 BM25 关键词召回
        self._ensure_bm25_ready()
        t_bm25 = time.perf_counter()
        bm25_hits = self.bm25.search(query, top_k=branch_k)
        bm25_ms = round((time.perf_counter() - t_bm25) * 1000, 1)

        # 阶段 3：双路结果合并去重
        merged_candidates = self._merge_and_dedup(dense_hits, bm25_hits)

        # 阶段 4：GPU 底层直连交叉精排，最终截取 Top-k
        final_hits, rerank_ms, rerank_engine = self._rerank_candidates(
            query=query,
            candidates=merged_candidates,
            top_k=final_k,
        )

        self._last_metrics = {
            "embed_ms": embed_info["embed_ms"],
            "cache_hit": embed_info["cache_hit"],
            "milvus_ms": milvus_ms,
            "bm25_ms": bm25_ms,
            "rerank_ms": rerank_ms,
            "rerank_engine": rerank_engine,
            "dense_hits": len(dense_hits),
            "bm25_hits": len(bm25_hits),
            "merged_candidates": len(merged_candidates),
            "total_retrieve_ms": round((time.perf_counter() - t_total) * 1000, 1),
        }
        return final_hits

    def inspect_collection(self, limit: int = 200) -> dict[str, Any]:
        client = self.client
        col_name = settings.milvus_collection_name
        exists = client.has_collection(col_name)

        physical_name = col_name
        try:
            alias_info = client.describe_alias(col_name)
            if isinstance(alias_info, dict) and alias_info.get("collection_name"):
                physical_name = alias_info["collection_name"]
        except Exception:
            pass

        if not exists:
            return {
                "connection": {
                    "uri": settings.milvus_uri,
                    "db_name": settings.milvus_db_name,
                    "collection_name": col_name,
                    "physical_collection": physical_name,
                    "embed_model": settings.embed_model_name,
                    "embed_dim": settings.embed_dim,
                },
                "exists": False,
                "row_count": 0,
                "fields": [],
                "indexes": [],
                "chunks": [],
                "cache_stats": self.cache.stats(),
            }

        desc = client.describe_collection(col_name)
        stats = client.get_collection_stats(col_name)

        fields: list[dict[str, Any]] = []
        for f in desc.get("fields", []):
            raw_type = f.get("type")
            try:
                type_name = DataType(raw_type).name
            except Exception:
                type_name = str(raw_type)
            fields.append(
                {
                    "name": f.get("name"),
                    "type": type_name,
                    "is_primary": bool(f.get("is_primary", False)),
                    "params": dict(f.get("params") or {}),
                }
            )

        indexes: list[dict[str, Any]] = []
        try:
            for idx_name in client.list_indexes(col_name):
                idx_info = client.describe_index(col_name, idx_name)
                indexes.append(
                    {
                        "index_name": idx_name,
                        "field_name": idx_info.get("field_name"),
                        "index_type": idx_info.get("index_type"),
                        "metric_type": idx_info.get("metric_type"),
                    }
                )
        except Exception:
            pass

        rows = client.query(
            collection_name=col_name,
            filter="id >= 0",
            output_fields=["id", "chunk_id", "type", "section", "title", "source", "text"],
            limit=limit,
        )
        chunks = sorted((dict(r) for r in rows), key=lambda x: x.get("id", 0))

        return {
            "connection": {
                "uri": settings.milvus_uri,
                "db_name": settings.milvus_db_name,
                "collection_name": col_name,
                "physical_collection": physical_name,
                "embed_model": settings.embed_model_name,
                "embed_dim": settings.embed_dim,
            },
            "exists": True,
            "row_count": int(stats.get("row_count", len(chunks))),
            "fields": fields,
            "indexes": indexes,
            "chunks": chunks,
            "cache_stats": self.cache.stats(),
        }

    @staticmethod
    def format_context(hits: list[dict[str, Any]]) -> str:
        blocks = []
        for idx, h in enumerate(hits, 1):
            channels = "+".join(h.get("recall_channels") or ["dense"])
            blocks.append(
                f"[{idx}] ({h.get('source', '知识库')} | 召回: {channels} | 精排分: {h.get('score', 0):.4f})\n{h.get('text', '')}"
            )
        return "\n\n".join(blocks)


rag_retriever = RagRetriever()