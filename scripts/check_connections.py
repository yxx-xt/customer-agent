import asyncio
import re
from urllib.parse import urlparse
from pymilvus import MilvusClient
from app.config import settings


def _parse_pg_target(dsn: str) -> str:
    clean_dsn = re.sub(r"^postgresql\+\w+://", "postgresql://", dsn.strip())
    parsed = urlparse(clean_dsn)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 5432
    dbname = (parsed.path or "").lstrip("/") or "postgres"
    return f"{host}:{port}/{dbname}"


async def check_postgres() -> None:
    raw_dsn = (
        getattr(settings, "postgres_dsn", "")
        or getattr(settings, "database_url", "")
    ).strip()

    if not raw_dsn:
        print("[SKIP] 未配置 POSTGRES_DSN，跳过 PostgreSQL 检测")
        return

    target = _parse_pg_target(raw_dsn)
    pg_dsn = re.sub(r"^postgresql\+\w+://", "postgresql://", raw_dsn)

    try:
        import asyncpg  # type: ignore

        conn = await asyncpg.connect(pg_dsn, timeout=5.0)
        try:
            # 使用会话级临时表验证建表与读写权限，连接断开自动销毁，不污染业务表
            await conn.execute("CREATE TEMP TABLE _conn_healthcheck (id INT);")
            await conn.execute("INSERT INTO _conn_healthcheck (id) VALUES (1);")
            count = await conn.fetchval("SELECT COUNT(*) FROM _conn_healthcheck;")
            print(f"[OK] PostgreSQL ({target}) 连接与建表正常，测试读写条数: {count}")
        finally:
            await conn.close()
    except ImportError:
        import psycopg  # type: ignore

        with psycopg.connect(pg_dsn, connect_timeout=5) as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE TEMP TABLE _conn_healthcheck (id INT);")
                cur.execute("INSERT INTO _conn_healthcheck (id) VALUES (1);")
                cur.execute("SELECT COUNT(*) FROM _conn_healthcheck;")
                count = cur.fetchone()[0]
                print(f"[OK] PostgreSQL ({target}) 连接与建表正常，测试读写条数: {count}")


def check_milvus() -> None:
    cli = MilvusClient(uri=settings.milvus_uri)
    db_name = settings.milvus_db_name
    col_name = settings.milvus_collection_name

    db_exists = True
    if db_name:
        db_exists = db_name in cli.list_databases()
        if db_exists:
            cli.use_database(db_name=db_name)

    if not db_exists:
        print(f"[WARN] Milvus ({settings.milvus_uri}) 连接正常 | 库 {db_name} 不存在")
        return

    # 1. 自动解析别名对应的物理集合名
    physical_name = col_name
    is_alias = False
    try:
        alias_info = cli.describe_alias(col_name)
        if isinstance(alias_info, dict) and alias_info.get("collection_name"):
            physical_name = alias_info["collection_name"]
            is_alias = physical_name != col_name
    except Exception:
        pass

    # 2. 校验物理集合是否存在并获取真实行数
    if not cli.has_collection(physical_name):
        print(
            f"[OK] Milvus ({settings.milvus_uri}) 连接正常 | "
            f"库 {db_name} 存在: True | 集合 {col_name} 尚未创建"
        )
        return

    stats = cli.get_collection_stats(physical_name)
    row_count = stats.get("row_count")

    # 兜底：若刚写入尚未触发 Segment Flush 导致 stats 为空，改用 count(*) 实时统计
    if row_count is None:
        try:
            res = cli.query(
                collection_name=physical_name,
                filter="",
                output_fields=["count(*)"],
            )
            if res and isinstance(res[0], dict):
                row_count = res[0].get("count(*)", 0)
        except Exception:
            row_count = 0

    col_display = (
        f"{col_name} -> 物理集合: {physical_name}" if is_alias else col_name
    )
    print(
        f"[OK] Milvus ({settings.milvus_uri}) 连接正常 | "
        f"库 {db_name} 存在: {db_exists} | 集合: {col_display} | 行数: {row_count}"
    )


async def main() -> None:
    await check_postgres()
    check_milvus()


if __name__ == "__main__":
    asyncio.run(main())