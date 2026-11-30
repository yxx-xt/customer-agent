from pymilvus import MilvusClient
from app.config import settings
from app.db.postgres import postgres_store


def check_postgres() -> None:
    postgres_store.init_tables()
    test_tid = "__conn_check__"
    postgres_store.add_message(test_tid, "user", "连接自检")
    msgs = postgres_store.get_messages(test_tid, limit=5)
    postgres_store.clear_session(test_tid)
    print(
        f"[OK] PostgreSQL ({settings.pg_host}:{settings.pg_port}/{settings.pg_db}) "
        f"连接与建表正常，测试读写条数: {len(msgs)}"
    )


def check_milvus() -> None:
    client = MilvusClient(uri=settings.milvus_uri)
    dbs = client.list_databases()
    db_ok = settings.milvus_db_name in dbs
    col_count = None
    if db_ok:
        client.use_database(db_name=settings.milvus_db_name)
        if settings.milvus_collection_name in client.list_collections():
            stats = client.get_collection_stats(collection_name=settings.milvus_collection_name)
            col_count = stats.get("row_count")
    print(
        f"[OK] Milvus ({settings.milvus_uri}) 连接正常 | "
        f"库 {settings.milvus_db_name} 存在: {db_ok} | "
        f"集合 {settings.milvus_collection_name} 行数: {col_count}"
    )


if __name__ == "__main__":
    check_postgres()
    check_milvus()