from array import array
from collections import OrderedDict
import hashlib
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pymilvus import DataType, MilvusClient
from app.config import settings

PROJECT_DIR = Path(__file__).resolve().parents[2]


class EmbeddingCache:
    """内存 LRU + SQLite 持久化双层向量缓存（按模型名隔离）"""

    def __init__(self, db_path: Path, max_memory_items: int = 2048) -> None:
        self.db_path = db_path
        self.max_memory_items = max_memory_items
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
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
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

    def get(self, model_name: str, text: str) -> list[float] | None:
        key = self._make_key(model_name, text)
        with self._lock:
            if key in self._mem:
                self._mem.move_to_end(key)
                self._hits += 1
                return self._mem[key]

            row = self._conn.execute(
                "SELECT vector FROM embedding_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if row is not None:
                vec = self._decode(row[0])
                self._put_mem(key, vec)
                self._hits += 1
                return vec

            self._misses += 1
            return None

    def set_many(self, model_name: str, items: list[tuple[str, list[float]]]) -> None:
        if not items:
            return
        rows = []
        with self._lock:
            for text, vec in items:
                key = self._make_key(model_name, text)
                self._put_mem(key, vec)
                rows.append((key, model_name, len(vec), self._encode(vec)))

            self._conn.executemany(
                """
                INSERT OR REPLACE INTO embedding_cache (cache_key, model_name, dim, vector)
                VALUES (?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total_disk = self._conn.execute(
                "SELECT COUNT(*) FROM embedding_cache"
            ).fetchone()[0]
            return {
                "db_path": str(self.db_path.name),
                "memory_items": len(self._mem),
                "disk_items": total_disk,
                "hits": self._hits,
                "misses": self._misses,
            }


class RagRetriever:
    def __init__(self) -> None:
        self._embeddings: GoogleGenerativeAIEmbeddings | None = None
        self._client: MilvusClient | None = None
        self._collection_ready: bool = False
        self._last_embed: dict[str, Any] = {"embed_ms": 0.0, "cache_hit": False}
        self._last_metrics: dict[str, Any] = {}
        self.cache = EmbeddingCache(
            db_path=PROJECT_DIR / "data" / "embedding_cache.db",
            max_memory_items=2048,
        )

    @property
    def embeddings(self) -> GoogleGenerativeAIEmbeddings:
        if self._embeddings is None:
            if not settings.google_api_key:
                raise RuntimeError("缺少 GOOGLE_API_KEY，请在 .env 中配置")
            self._embeddings = GoogleGenerativeAIEmbeddings(
                model=settings.embed_model_name,
                google_api_key=settings.google_api_key,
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

    def get_last_metrics(self) -> dict[str, Any]:
        return dict(self._last_metrics)

    def embed_query(self, text: str) -> list[float]:
        t0 = time.perf_counter()
        cached = self.cache.get(settings.embed_model_name, text)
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
            cached = self.cache.get(settings.embed_model_name, text)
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

    def retrieve(self, query: str, k: int = 3) -> list[dict[str, Any]]:
        t_total = time.perf_counter()
        client = self.client

        if not self._collection_ready:
            if not client.has_collection(settings.milvus_collection_name):
                self._last_metrics = {
                    "embed_ms": 0.0,
                    "cache_hit": False,
                    "milvus_ms": 0.0,
                    "total_retrieve_ms": round((time.perf_counter() - t_total) * 1000, 1),
                }
                return []
            self._collection_ready = True

        query_vec = self.embed_query(query)
        embed_info = dict(self._last_embed)

        t_search = time.perf_counter()
        res = client.search(
            collection_name=settings.milvus_collection_name,
            data=[query_vec],
            limit=k,
            output_fields=["chunk_id", "type", "section", "title", "source", "text"],
        )
        milvus_ms = round((time.perf_counter() - t_search) * 1000, 1)

        self._last_metrics = {
            "embed_ms": embed_info["embed_ms"],
            "cache_hit": embed_info["cache_hit"],
            "milvus_ms": milvus_ms,
            "total_retrieve_ms": round((time.perf_counter() - t_total) * 1000, 1),
        }

        hits: list[dict[str, Any]] = []
        for item in (res[0] if res else []):
            entity = item.get("entity", {})
            hits.append(
                {
                    "chunk_id": entity.get("chunk_id", item.get("id")),
                    "type": entity.get("type", "knowledge"),
                    "section": entity.get("section", ""),
                    "title": entity.get("title", ""),
                    "source": entity.get("source", "knowledge.txt"),
                    "text": entity.get("text", ""),
                    "score": float(item.get("distance", 0.0)),
                }
            )
        return hits

    def inspect_collection(self, limit: int = 200) -> dict[str, Any]:
        client = self.client
        col_name = settings.milvus_collection_name
        exists = client.has_collection(col_name)
        if not exists:
            return {
                "connection": {
                    "uri": settings.milvus_uri,
                    "db_name": settings.milvus_db_name,
                    "collection_name": col_name,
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
            blocks.append(
                f"[{idx}] ({h.get('source', '知识库')} | 相关度: {h.get('score', 0):.4f})\n{h.get('text', '')}"
            )
        return "\n\n".join(blocks)


rag_retriever = RagRetriever()