import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
WORKSPACE_DIR = PROJECT_DIR.parent

# 优先加载项目级 .env，其次加载工作区根目录 .env
for env_candidate in (PROJECT_DIR / ".env", WORKSPACE_DIR / ".env"):
    if env_candidate.exists():
        load_dotenv(dotenv_path=env_candidate, override=True)
        break
else:
    load_dotenv(override=True)


@dataclass(frozen=True)
class Settings:
    # Milvus 配置
    milvus_uri: str = os.getenv("MILVUS_URI", "http://localhost:19530")
    milvus_db_name: str = os.getenv("MILVUS_DB_NAME", "db_ragai")
    milvus_collection_name: str = os.getenv("MILVUS_COLLECTION_NAME", "coll_ai")
    embed_dim: int = int(os.getenv("EMBED_DIM", "3072"))

    # Embedding 模型配置 (Gemini)
    embed_model_name: str = os.getenv("EMBED_MODEL_NAME", "gemini-embedding-001")
    google_api_key: str = os.getenv("GOOGLE_API_KEY", "")

    # --- RAG 混合检索与本地 FlagReranker 精排配置 ---
    score_threshold: float = 0.35
    rag_recall_top_k: int = 4
    rag_final_top_k: int = 4
    enable_rerank: bool = True
    rerank_model_dir: str = str(Path(__file__).resolve().parents[1] / "models" / "reranker")
    rerank_use_fp16: bool = True

    # 知识库默认路径与检索阈值
    knowledge_file: str = os.getenv("KNOWLEDGE_FILE", "data/knowledge.txt")
    score_threshold: float = float(os.getenv("RAG_SCORE_THRESHOLD", "0.55"))

    # PostgreSQL 配置（不再硬编码真实密码）
    pg_host: str = os.getenv("PG_HOST", "127.0.0.1")
    pg_port: int = int(os.getenv("PG_PORT", "5432"))
    pg_user: str = os.getenv("PG_USER", "chatuser")
    pg_password: str = os.getenv("PG_PASSWORD", "")
    pg_db: str = os.getenv("PG_DB", "chat_history")

    # LLM 配置
    zhipuai_api_key: str = os.getenv("ZHIPUAI_API_KEY", "")
    zhipuai_base_url: str = os.getenv("ZHIPUAI_BASE_URL", "https://open.bigmodel.cn/api/paas/v4/")
    llm_model: str = os.getenv("LLM_MODEL", "glm-5.3-flashx")
    rewrite_llm_model: str = os.getenv("REWRITE_LLM_MODEL", "glm-4-flashx").strip()

    # 安全与限流配置
    api_access_token: str = os.getenv("API_ACCESS_TOKEN", "")
    rate_limit_per_minute: int = int(os.getenv("RATE_LIMIT_PER_MINUTE", "30"))
    cors_origins_raw: str = os.getenv(
        "CORS_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000"
    )

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.cors_origins_raw.split(",") if o.strip()]

    def validate(self) -> None:
        missing = []
        if not self.pg_password:
            missing.append("PG_PASSWORD")
        if not self.zhipuai_api_key:
            missing.append("ZHIPUAI_API_KEY")
        if not self.google_api_key:
            missing.append("GOOGLE_API_KEY")
        if missing:
            raise RuntimeError(
                f"缺少必要的安全环境变量: {', '.join(missing)}，请在 .env 文件中配置。"
            )


settings = Settings()