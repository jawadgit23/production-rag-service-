"""SQLite application database (users and document records).

Vectors live in Qdrant; this module stores ownership, hashes and status.
Each call opens a short-lived connection, so it is safe to call from worker
threads via ``asyncio.to_thread``. PostgreSQL is the planned production swap.
"""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    file_name TEXT NOT NULL,
    file_hash TEXT NOT NULL,
    file_type TEXT NOT NULL,
    file_size INTEGER NOT NULL,
    storage_path TEXT NOT NULL,
    upload_date TEXT NOT NULL,
    status TEXT NOT NULL,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    page_count INTEGER,
    warnings TEXT NOT NULL DEFAULT '',
    error TEXT,
    UNIQUE (user_id, file_hash)
);
CREATE INDEX IF NOT EXISTS idx_documents_user ON documents (user_id);
"""


def utc_now() -> str:
    """ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    """Thin synchronous wrapper around sqlite3."""

    def __init__(self, path: str) -> None:
        self.path = path
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._shared: sqlite3.Connection | None = None
        self._lock = threading.RLock()  # serialises use of the single shared in-memory connection
        if path == ":memory:":  # one shared connection keeps the in-memory DB alive
            self._shared = sqlite3.connect(path, check_same_thread=False)
            self._shared.row_factory = sqlite3.Row
        self._init_schema()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        """Yield a connection inside a transaction (commit on success, rollback on error).

        The shared in-memory connection is guarded by a lock: without it, one
        thread's rollback could silently undo another thread's uncommitted insert.
        """
        if self._shared is not None:
            with self._lock:
                try:
                    yield self._shared
                    self._shared.commit()
                except Exception:
                    self._shared.rollback()
                    raise
            return
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(SCHEMA)

    # ------------------------------------------------------------- users
    def create_user(self, user_id: str, email: str, password_hash: str) -> None:
        """Insert a user; raises ``sqlite3.IntegrityError`` if the email exists."""
        with self._conn() as c:
            c.execute("INSERT INTO users VALUES (?,?,?,?)", (user_id, email, password_hash, utc_now()))

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        return dict(row) if row else None

    def get_user(self, user_id: str) -> dict[str, Any] | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
        return dict(row) if row else None

    # --------------------------------------------------------- documents
    def add_document(self, rec: dict[str, Any]) -> None:
        """Insert a document row; raises ``sqlite3.IntegrityError`` on duplicate hash."""
        cols = ",".join(rec)
        marks = ",".join("?" for _ in rec)
        with self._conn() as c:
            c.execute(f"INSERT INTO documents ({cols}) VALUES ({marks})", tuple(rec.values()))

    def update_document(self, document_id: str, **fields: Any) -> None:
        sets = ",".join(f"{k} = ?" for k in fields)
        with self._conn() as c:
            c.execute(f"UPDATE documents SET {sets} WHERE document_id = ?", (*fields.values(), document_id))

    def get_document(self, user_id: str, document_id: str) -> dict[str, Any] | None:
        with self._conn() as c:
            row = c.execute(
                "SELECT * FROM documents WHERE user_id = ? AND document_id = ?", (user_id, document_id)
            ).fetchone()
        return dict(row) if row else None

    def find_by_hash(self, user_id: str, file_hash: str) -> dict[str, Any] | None:
        with self._conn() as c:
            row = c.execute(
                "SELECT * FROM documents WHERE user_id = ? AND file_hash = ?", (user_id, file_hash)
            ).fetchone()
        return dict(row) if row else None

    def list_documents(self, user_id: str) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM documents WHERE user_id = ? ORDER BY upload_date DESC", (user_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_document(self, document_id: str) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
