"""PostgreSQL + pgvector connection pool, schema initialization, and LangGraph checkpointer."""

import atexit
import logging
from contextlib import contextmanager
from typing import Generator, Optional

from langgraph.checkpoint.postgres import PostgresSaver
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import get_settings

logger = logging.getLogger(__name__)

_pool: Optional[ConnectionPool] = None


def _configure_connection(conn) -> None:
    """Register pgvector type adapters on each pooled psycopg3 connection."""
    try:
        register_vector(conn)
    except Exception:
        # Vector extension may not exist yet before init_db creates it
        pass


def get_pool() -> ConnectionPool:
    """Return or initialize the singleton psycopg3 ConnectionPool."""
    global _pool
    if _pool is None:
        settings = get_settings()
        _pool = ConnectionPool(
            conninfo=settings.database_url,
            min_size=2,
            max_size=10,
            open=True,
            configure=_configure_connection,
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
            },
        )
        atexit.register(close_pool)
    return _pool


def close_pool() -> None:
    """Close the connection pool cleanly on application shutdown."""
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


@contextmanager
def get_db_conn() -> Generator:
    """Yield a connection from the pool."""
    pool = get_pool()
    with pool.connection() as conn:
        yield conn


def get_checkpointer() -> PostgresSaver:
    """Return a PostgresSaver backed by the shared connection pool."""
    return PostgresSaver(get_pool())


def init_db() -> None:
    """Initialize pgvector extension, code_chunks table, indexes, and LangGraph checkpointer tables."""
    settings = get_settings()
    dim = settings.embedding_dim

    statements = [
        "CREATE EXTENSION IF NOT EXISTS vector;",
        f"""
        CREATE TABLE IF NOT EXISTS code_chunks (
            id BIGSERIAL PRIMARY KEY,
            repo_name TEXT NOT NULL,
            file_path TEXT NOT NULL,
            symbol_name TEXT NOT NULL DEFAULT '',
            chunk_type TEXT NOT NULL DEFAULT 'module',
            start_line INTEGER NOT NULL,
            end_line INTEGER NOT NULL,
            content TEXT NOT NULL,
            content_tsv TSVECTOR GENERATED ALWAYS AS (
                to_tsvector(
                    'english',
                    coalesce(file_path, '') || ' ' ||
                    coalesce(symbol_name, '') || ' ' ||
                    coalesce(content, '')
                )
            ) STORED,
            embedding VECTOR({dim}),
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_code_chunks_repo ON code_chunks (repo_name);",
        "CREATE INDEX IF NOT EXISTS idx_code_chunks_tsv ON code_chunks USING GIN (content_tsv);",
        "CREATE INDEX IF NOT EXISTS idx_code_chunks_embedding ON code_chunks USING hnsw (embedding vector_cosine_ops);",
        """
        CREATE TABLE IF NOT EXISTS triage_runs (
            thread_id TEXT PRIMARY KEY,
            repo_name TEXT NOT NULL,
            repo_path TEXT NOT NULL,
            event_type TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'running',
            reviewer TEXT DEFAULT '',
            feedback TEXT DEFAULT '',
            github_comment_url TEXT DEFAULT '',
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """,
    ]

    with get_db_conn() as conn:
        with conn.cursor() as cur:
            for stmt in statements:
                cur.execute(stmt)
        register_vector(conn)

    checkpointer = get_checkpointer()
    checkpointer.setup()
    logger.info("PostgreSQL schema, pgvector indexes, and LangGraph checkpointer initialized.")
