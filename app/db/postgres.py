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

    @contextmanager
    def connection(self):
        conn = self.pool.getconn()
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
                        s.updated_at,
                        COUNT(m.id)::int AS message_count
                    FROM chat_sessions s
                    LEFT JOIN chat_messages m ON s.thread_id = m.thread_id
                    WHERE s.thread_id NOT LIKE '\\_\\_%' ESCAPE '\\'
                    GROUP BY s.thread_id, s.status, s.updated_at
                    ORDER BY s.updated_at DESC
                    LIMIT %s;
                    """,
                    (limit,),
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


postgres_store = PostgresStore()