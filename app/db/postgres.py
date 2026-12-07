from contextlib import contextmanager
import json, threading
from typing import Any
import psycopg2
from psycopg2.extras import RealDictCursor
from psycopg2.pool import ThreadedConnectionPool
from app.config import settings

INIT_SQL = """
CREATE TABLE IF NOT EXISTS chat_sessions (
    thread_id VARCHAR(128) PRIMARY KEY, status VARCHAR(32) NOT NULL DEFAULT 'active',
    handed_off BOOLEAN NOT NULL DEFAULT FALSE, ticket_id VARCHAR(64),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS chat_messages (
    id BIGSERIAL PRIMARY KEY, thread_id VARCHAR(128) NOT NULL REFERENCES chat_sessions(thread_id) ON DELETE CASCADE,
    role VARCHAR(32) NOT NULL, content TEXT NOT NULL, rewritten_question TEXT,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_chat_messages_thread_id_id ON chat_messages (thread_id, id);
"""

_UPSERT_SESSION = """
INSERT INTO chat_sessions (thread_id, status, updated_at) VALUES (%s, 'active', NOW())
ON CONFLICT (thread_id) DO UPDATE SET status = 'active', updated_at = NOW();
"""


class PostgresStore:
    def __init__(self, minconn: int = 1, maxconn: int = 10) -> None:
        self._min, self._max, self._pool, self._lock = minconn, maxconn, None, threading.Lock()
        self._cfg = dict(
            host=settings.pg_host, port=settings.pg_port, user=settings.pg_user,
            password=settings.pg_password, dbname=settings.pg_db, connect_timeout=5,
            keepalives=1, keepalives_idle=30, keepalives_interval=10, keepalives_count=3,
        )

    @property
    def pool(self) -> ThreadedConnectionPool:
        if not self._pool:
            with self._lock:
                if not self._pool:
                    self._pool = ThreadedConnectionPool(self._min, self._max, **self._cfg)
        return self._pool

    def close_pool(self) -> None:
        with self._lock:
            if self._pool:
                self._pool.closeall()
                self._pool = None

    @contextmanager
    def connection(self):
        conn, last_err = None, None
        for _ in range(self._max + 1):
            c = self.pool.getconn()
            try:
                if c.closed:
                    self.pool.putconn(c, close=True)
                    continue
                with c.cursor() as cur:
                    cur.execute("SELECT 1;")
                conn = c
                break
            except psycopg2.Error as exc:
                last_err = exc
                self.pool.putconn(c, close=True)
        if not conn:
            raise psycopg2.OperationalError(f"无法获取可用的 PostgreSQL 连接: {last_err}")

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

    def _query(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        with self.connection() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]

    def _exec(self, sql: str, params: tuple = ()) -> int:
        with self.connection() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.rowcount

    def init_tables(self) -> None:
        self._exec(INIT_SQL)

    def ensure_session(self, thread_id: str) -> None:
        self._exec(_UPSERT_SESSION, (thread_id,))

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        return self._query(
            """SELECT s.thread_id, s.status, s.handed_off, s.ticket_id, s.created_at, s.updated_at, COUNT(m.id)::int AS message_count
               FROM chat_sessions s LEFT JOIN chat_messages m ON s.thread_id = m.thread_id
               WHERE s.thread_id NOT LIKE %s ESCAPE '\\'
               GROUP BY s.thread_id ORDER BY s.updated_at DESC LIMIT %s;""",
            ("\\_\\_%", limit),
        )

    def add_message(self, thread_id: str, role: str, content: str, rewritten_question: str | None = None, metadata: dict[str, Any] | None = None) -> None:
        with self.connection() as conn, conn.cursor() as cur:
            cur.execute(_UPSERT_SESSION, (thread_id,))
            cur.execute(
                "INSERT INTO chat_messages (thread_id, role, content, rewritten_question, metadata) VALUES (%s, %s, %s, %s, %s::jsonb);",
                (thread_id, role, content, rewritten_question, json.dumps(metadata or {}, ensure_ascii=False)),
            )

    def add_turn_messages(self, thread_id: str, user_content: str, assistant_content: str, rewritten_question: str | None = None, user_metadata: dict[str, Any] | None = None, assistant_metadata: dict[str, Any] | None = None) -> None:
        u_meta, a_meta = json.dumps(user_metadata or {}, ensure_ascii=False), json.dumps(assistant_metadata or {}, ensure_ascii=False)
        with self.connection() as conn, conn.cursor() as cur:
            cur.execute(_UPSERT_SESSION, (thread_id,))
            cur.execute(
                "INSERT INTO chat_messages (thread_id, role, content, rewritten_question, metadata) VALUES (%s, 'user', %s, %s, %s::jsonb), (%s, 'assistant', %s, %s, %s::jsonb);",
                (thread_id, user_content, rewritten_question, u_meta, thread_id, assistant_content, rewritten_question, a_meta),
            )

    def get_messages(self, thread_id: str, limit: int = 50) -> list[dict[str, Any]]:
        return self._query(
            "SELECT * FROM (SELECT id, thread_id, role, content, rewritten_question, metadata, created_at FROM chat_messages WHERE thread_id = %s ORDER BY id DESC LIMIT %s) t ORDER BY id ASC;",
            (thread_id, limit),
        )

    def get_rewrite_context(self, thread_id: str, limit: int = 8) -> list[dict[str, Any]]:
        return self._query(
            "SELECT role, content FROM (SELECT id, role, content FROM chat_messages WHERE thread_id = %s AND COALESCE((metadata->>'exclude_from_context')::boolean, FALSE) = FALSE ORDER BY id DESC LIMIT %s) t ORDER BY id ASC;",
            (thread_id, limit),
        )

    def clear_session(self, thread_id: str) -> None:
        with self.connection() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM chat_messages WHERE thread_id = %s;", (thread_id,))
            cur.execute("UPDATE chat_sessions SET status = 'cleared', handed_off = FALSE, ticket_id = NULL, updated_at = NOW() WHERE thread_id = %s;", (thread_id,))

    def delete_session(self, thread_id: str) -> bool:
        return self._exec("DELETE FROM chat_sessions WHERE thread_id = %s;", (thread_id,)) > 0

    def inspect_database(self, thread_id: str | None = None, message_limit: int = 100) -> dict[str, Any]:
        cols = self._query("SELECT table_name, column_name, data_type, character_maximum_length, is_nullable, column_default FROM information_schema.columns WHERE table_schema = 'public' AND table_name IN ('chat_sessions', 'chat_messages') ORDER BY table_name, ordinal_position;")
        idxs = self._query("SELECT tablename, indexname, indexdef FROM pg_indexes WHERE schemaname = 'public' AND tablename IN ('chat_sessions', 'chat_messages') ORDER BY tablename, indexname;")
        s_cnt = self._query("SELECT COUNT(*)::int AS cnt FROM chat_sessions WHERE thread_id NOT LIKE %s ESCAPE '\\';", ("\\_\\_%",))[0]["cnt"]
        m_cnt = self._query("SELECT COUNT(*)::int AS cnt FROM chat_messages WHERE thread_id NOT LIKE %s ESCAPE '\\';", ("\\_\\_%",))[0]["cnt"]
        msgs = self._query(
            f"SELECT id, thread_id, role, content, rewritten_question, metadata, created_at FROM chat_messages WHERE {'thread_id = %s' if thread_id else 'thread_id NOT LIKE %s ESCAPE \'\\\''} ORDER BY id DESC LIMIT %s;",
            (thread_id or "\\_\\_%", message_limit),
        )
        sessions = self.list_sessions(limit=100)
        for item in (*sessions, *msgs):
            for k in ("created_at", "updated_at"):
                if item.get(k):
                    item[k] = item[k].isoformat()
        schemas = {t: [c for c in cols if c["table_name"] == t] for t in ("chat_sessions", "chat_messages")}
        return {"connection": {"host": settings.pg_host, "port": settings.pg_port, "database": settings.pg_db, "user": settings.pg_user}, "counts": {"sessions": s_cnt, "messages": m_cnt}, "schemas": schemas, "indexes": idxs, "sessions": sessions, "messages": msgs}


postgres_store = PostgresStore()