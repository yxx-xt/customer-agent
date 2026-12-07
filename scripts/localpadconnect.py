import psycopg2
from pymilvus import connections, utility, Collection

# ================= 配置区域 =================
PG_CONFIG = {
    "host": "127.0.0.1",
    "port": 5432,
    "user": "chatuser",
    "password": "200345",  # 替换为你的 PostgreSQL 实际密码
    "dbname": "chat_db",  # 替换为你的业务数据库名（如 postgres 或 chat_db）
    "connect_timeout": 5
}

MILVUS_HOST = "127.0.0.1"
MILVUS_PORT = "19530"


# ===========================================

def verify_postgres():
    print("--- 1. 验证 PostgreSQL (127.0.0.1:5432) ---")
    try:
        conn = psycopg2.connect(**PG_CONFIG)
        cur = conn.cursor()

        # 查询所有非系统数据库
        cur.execute("SELECT datname FROM pg_database WHERE datistemplate = false;")
        dbs = [row[0] for row in cur.fetchall()]
        print(f"✅ 连接成功！当前实例包含数据库: {dbs}")

        # 查询当前连接库下的所有 public 表及大致行数
        cur.execute("""
            SELECT table_name 
            FROM information_schema.tables 
            WHERE table_schema = 'public' 
            ORDER BY table_name;
        """)
        tables = [row[0] for row in cur.fetchall()]
        print(f"📋 当前库 ({PG_CONFIG['dbname']}) 下的业务表 ({len(tables)} 张):")
        for tbl in tables:
            cur.execute(f'SELECT COUNT(*) FROM "{tbl}";')
            count = cur.fetchone()[0]
            print(f"   - {tbl}: {count} 条记录")

        cur.close()
        conn.close()
    except Exception as e:
        print(f"❌ PostgreSQL 验证失败: {e}")


def verify_milvus():
    print("\n--- 2. 验证 Milvus (127.0.0.1:19530) ---")
    try:
        connections.connect(alias="default", host=MILVUS_HOST, port=MILVUS_PORT, timeout=10)
        collections = utility.list_collections()
        print(f"✅ 连接成功！当前实例包含 Collection ({len(collections)} 个): {collections}")

        for col_name in collections:
            col = Collection(col_name)
            col.flush()
            print(f"   - {col_name}: 实体总数 (num_entities) = {col.num_entities}")

        connections.disconnect("default")
    except Exception as e:
        print(f"❌ Milvus 验证失败: {e}")


if __name__ == "__main__":
    verify_postgres()
    verify_milvus()