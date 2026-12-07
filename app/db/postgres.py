from contextlib import contextmanager
import json
import threading
from typing import Any
import psycopg2
from psycopg2.extras import RealDictCursor
from psycopg2.pool import ThreadedConnectionPool
from app.config import settings

INIT_SQL = """
CREATE TABLE IF NOT EXISTS chat_sessions (
    thread_id VARCHAR(128) PRIMARY KEY,
    status VARCHAR(32) NOT NULL DEFAULT 'active',
    handed_off BOOLEAN NOT NULL DEFAULT FALSE,
    ticket_id VARCHAR(64),
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id BIGSERIAL PRIMARY KEY,
    thread_id VARCHAR(128) NOT NULL REFERENCES chat_sessions(thread_id) ON DELETE CASCADE,
    role VARCHAR(32) NOT NULL,
    content TEXT NOT NULL,
    rewritten_question TEXT,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chat_messages_thread_id_id
    ON chat_messages (thread_id, id);
"""


class PostgresStore:
    def __init__(self, minconn: int = 1, maxconn: int = 10) -> None:
        self._minconn = minconn
        self._maxconn = maxconn
        self._pool: ThreadedConnectionPool | None = None
        self._pool_lock = threading.Lock()
        self._conn_params = {
            "host": settings.pg_host,
            "port": settings.pg_port,
            "user": settings.pg_user,
            "password": settings.pg_password,
            "dbname": settings.pg_db,
            "connect_timeout": 5,
            "keepalives": 1,
            "keepalives_idle": 30,
            "keepalives_interval": 10,
            "keepalives_count": 3,
        }

    @property
    def pool(self) -> ThreadedConnectionPool:
        if self._pool is None:
            with self._pool_lock:
                if self._pool is None:
                    self._pool = ThreadedConnectionPool(
                        minconn=self._minconn,
                        maxconn=self._maxconn,
                        **self._conn_params,
                    )
        return self._pool

    def close_pool(self) -> None:
        with self._pool_lock:
            if self._pool is not None:
                self._pool.closeall()
                self._pool = None

    def _acquire_healthy_conn(self):
        """从连接池取出连接并执行 SELECT 1 探活，自动淘汰容器重启后的失效连接。"""
        attempts = self._maxconn + 1
        last_err: Exception | None = None
        for _ in range(attempts):
            conn = self.pool.getconn()
            try:
                if conn.closed:
                    self.pool.putconn(conn, close=True)
                    continue
                with conn.cursor() as cur:
                    cur.execute("SELECT 1;")
                return conn
            except psycopg2.Error as exc:
                last_err = exc
                self.pool.putconn(conn, close=True)
        raise psycopg2.OperationalError(f"无法获取可用的 PostgreSQL 连接: {last_err}")

    @contextmanager
    def connection(self):
        conn = self._acquire_healthy_conn()
        broken = False
        try:
            yield conn
            conn.commit()
        except (psycopg2.OperationalError, psycopg2.InterfaceError):
            broken = True
            raise
        except Exception:
            if not conn.closed:
                conn.rollback()
            raise
        finally:
            self.pool.putconn(conn, close=broken or bool(conn.closed))

    def init_tables(self) -> None:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(INIT_SQL)

    def ensure_session(self, thread_id: str) -> None:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO chat_sessions (thread_id, status, updated_at)
                    VALUES (%s, 'active', NOW())
                    ON CONFLICT (thread_id)
                    DO UPDATE SET status = 'active', updated_at = NOW();
                    """,
                    (thread_id,),
                )

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT
                        s.thread_id,
                        s.status,
                        s.handed_off,
                        s.ticket_id,
                        s.created_at,
                        s.updated_at,
                        COUNT(m.id)::int AS message_count
                    FROM chat_sessions s
                    LEFT JOIN chat_messages m ON s.thread_id = m.thread_id
                    WHERE s.thread_id NOT LIKE %s ESCAPE '\\'
                    GROUP BY s.thread_id, s.status, s.handed_off, s.ticket_id, s.created_at, s.updated_at
                    ORDER BY s.updated_at DESC
                    LIMIT %s;
                    """,
                    ("\\_\\_%", limit),
                )
                rows = cur.fetchall()
        return [dict(r) for r in rows]

    def add_message(
        self,
        thread_id: str,
        role: str,
        content: str,
        rewritten_question: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        payload = json.dumps(metadata or {}, ensure_ascii=False)
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO chat_sessions (thread_id, status, updated_at)
                    VALUES (%s, 'active', NOW())
                    ON CONFLICT (thread_id)
                    DO UPDATE SET status = 'active', updated_at = NOW();
                    """,
                    (thread_id,),
                )
                cur.execute(
                    """
                    INSERT INTO chat_messages (thread_id, role, content, rewritten_question, metadata)
                    VALUES (%s, %s, %s, %s, %s::jsonb);
                    """,
                    (thread_id, role, content, rewritten_question, payload),
                )

    def add_turn_messages(
        self,
        thread_id: str,
        user_content: str,
        assistant_content: str,
        rewritten_question: str | None = None,
        user_metadata: dict[str, Any] | None = None,
        assistant_metadata: dict[str, Any] | None = None,
    ) -> None:
        """在单个数据库事务内原子完成会话活跃度更新与一问一答写入。"""
        user_payload = json.dumps(user_metadata or {}, ensure_ascii=False)
        assistant_payload = json.dumps(assistant_metadata or {}, ensure_ascii=False)
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO chat_sessions (thread_id, status, updated_at)
                    VALUES (%s, 'active', NOW())
                    ON CONFLICT (thread_id)
                    DO UPDATE SET status = 'active', updated_at = NOW();
                    """,
                    (thread_id,),
                )
                cur.execute(
                    """
                    INSERT INTO chat_messages (thread_id, role, content, rewritten_question, metadata)
                    VALUES
                        (%s, 'user', %s, %s, %s::jsonb),
                        (%s, 'assistant', %s, %s, %s::jsonb);
                    """,
                    (
                        thread_id,
                        user_content,
                        rewritten_question,
                        user_payload,
                        thread_id,
                        assistant_content,
                        rewritten_question,
                        assistant_payload,
                    ),
                )

    def get_messages(self, thread_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self.connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT id, thread_id, role, content, rewritten_question, metadata, created_at
                    FROM (
                        SELECT id, thread_id, role, content, rewritten_question, metadata, created_at
                        FROM chat_messages
                        WHERE thread_id = %s
                        ORDER BY id DESC
                        LIMIT %s
                    ) recent
                    ORDER BY id ASC;
                    """,
                    (thread_id, limit),
                )
                rows = cur.fetchall()
        return [dict(r) for r in rows]

    def get_rewrite_context(self, thread_id: str, limit: int = 8) -> list[dict[str, Any]]:
        """轻量查询最近几轮有效对话纯文本，供意图改写使用，避免拉取大体积 JSONB。"""
        with self.connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT role, content
                    FROM (
                        SELECT id, role, content
                        FROM chat_messages
                        WHERE thread_id = %s
                          AND COALESCE((metadata->>'exclude_from_context')::boolean, FALSE) = FALSE
                        ORDER BY id DESC
                        LIMIT %s
                    ) recent
                    ORDER BY id ASC;
                    """,
                    (thread_id, limit),
                )
                rows = cur.fetchall()
        return [dict(r) for r in rows]

    def clear_session(self, thread_id: str) -> None:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM chat_messages WHERE thread_id = %s;", (thread_id,))
                cur.execute(
                    """
                    UPDATE chat_sessions
                    SET status = 'cleared', handed_off = FALSE, ticket_id = NULL, updated_at = NOW()
                    WHERE thread_id = %s;
                    """,
                    (thread_id,),
                )

    def delete_session(self, thread_id: str) -> bool:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM chat_sessions WHERE thread_id = %s;", (thread_id,))
                return cur.rowcount > 0

    def inspect_database(
        self, thread_id: str | None = None, message_limit: int = 100
    ) -> dict[str, Any]:
        with self.connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT
                        table_name,
                        column_name,
                        data_type,
                        character_maximum_length,
                        is_nullable,
                        column_default
                    FROM information_schema.columns
                    WHERE table_schema = 'public'
                      AND table_name IN ('chat_sessions', 'chat_messages')
                    ORDER BY table_name, ordinal_position;
                    """
                )
                columns = [dict(r) for r in cur.fetchall()]

                cur.execute(
                    """
                    SELECT tablename, indexname, indexdef
                    FROM pg_indexes
                    WHERE schemaname = 'public'
                      AND tablename IN ('chat_sessions', 'chat_messages')
                    ORDER BY tablename, indexname;
                    """
                )
                indexes = [dict(r) for r in cur.fetchall()]

                cur.execute(
                    """
                    SELECT COUNT(*)::int AS cnt
                    FROM chat_sessions
                    WHERE thread_id NOT LIKE %s ESCAPE '\\';
                    """,
                    ("\\_\\_%",),
                )
                session_total = cur.fetchone()["cnt"]

                cur.execute(
                    """
                    SELECT COUNT(*)::int AS cnt
                    FROM chat_messages
                    WHERE thread_id NOT LIKE %s ESCAPE '\\';
                    """,
                    ("\\_\\_%",),
                )
                message_total = cur.fetchone()["cnt"]

                if thread_id:
                    cur.execute(
                        """
                        SELECT id, thread_id, role, content, rewritten_question, metadata, created_at
                        FROM chat_messages
                        WHERE thread_id = %s
                        ORDER BY id DESC
                        LIMIT %s;
                        """,
                        (thread_id, message_limit),
                    )
                else:
                    cur.execute(
                        """
                        SELECT id, thread_id, role, content, rewritten_question, metadata, created_at
                        FROM chat_messages
                        WHERE thread_id NOT LIKE %s ESCAPE '\\'
                        ORDER BY id DESC
                        LIMIT %s;
                        """,
                        ("\\_\\_%", message_limit),
                    )
                messages = [dict(r) for r in cur.fetchall()]

        sessions = self.list_sessions(limit=100)
        for s in sessions:
            if s.get("created_at"):
                s["created_at"] = s["created_at"].isoformat()
            if s.get("updated_at"):
                s["updated_at"] = s["updated_at"].isoformat()
        for m in messages:
            if m.get("created_at"):
                m["created_at"] = m["created_at"].isoformat()

        schemas: dict[str, list[dict[str, Any]]] = {
            "chat_sessions": [],
            "chat_messages": [],
        }
        for col in columns:
            tname = col["table_name"]
            if tname in schemas:
                schemas[tname].append(col)

        return {
            "connection": {
                "host": settings.pg_host,
                "port": settings.pg_port,
                "database": settings.pg_db,
                "user": settings.pg_user,
            },
            "counts": {
                "sessions": session_total,
                "messages": message_total,
            },
            "schemas": schemas,
            "indexes": indexes,
            "sessions": sessions,
            "messages": messages,
        }


postgres_store = PostgresStore()