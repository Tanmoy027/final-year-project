"""SQLite storage for users, conversations, messages and memories.

Uses only the Python standard library. Every call opens its own short-lived
connection, so the module is safe to use from FastAPI worker threads and from
the background threads that update memory after each answer.

The database file defaults to ``data/app/bdlegal.db`` and can be moved with the
``BDLEGAL_DB_PATH`` environment variable.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "app" / "bdlegal.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id                   TEXT PRIMARY KEY,
    email                TEXT NOT NULL UNIQUE,
    name                 TEXT NOT NULL,
    password_hash        TEXT NOT NULL,
    save_memories        INTEGER NOT NULL DEFAULT 1,
    reference_past_chats INTEGER NOT NULL DEFAULT 1,
    created_at           REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    id                TEXT PRIMARY KEY,
    user_id           TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title             TEXT NOT NULL,
    summary           TEXT NOT NULL DEFAULT '',
    summarized_count  INTEGER NOT NULL DEFAULT 0,
    recall_text       TEXT NOT NULL DEFAULT '',
    recall_embedding  BLOB,
    created_at        REAL NOT NULL,
    updated_at        REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conv_user ON conversations(user_id, updated_at);

CREATE TABLE IF NOT EXISTS messages (
    id               TEXT PRIMARY KEY,
    conversation_id  TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role             TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content          TEXT NOT NULL,
    kind             TEXT NOT NULL DEFAULT 'text',
    meta             TEXT NOT NULL DEFAULT '{}',
    created_at       REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conversation_id, created_at);

CREATE TABLE IF NOT EXISTS memories (
    id                      TEXT PRIMARY KEY,
    user_id                 TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    content                 TEXT NOT NULL,
    source                  TEXT NOT NULL DEFAULT 'auto',
    source_conversation_id  TEXT,
    created_at              REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mem_user ON memories(user_id, created_at);
"""


def db_path() -> Path:
    return Path(os.environ.get("BDLEGAL_DB_PATH") or DEFAULT_DB_PATH)


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with connect() as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(SCHEMA)


def _new_id() -> str:
    return uuid.uuid4().hex


def _row(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


# ---------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------
def create_user(email: str, name: str, password_hash: str) -> dict[str, Any]:
    user = {
        "id": _new_id(),
        "email": email.strip().lower(),
        "name": name.strip(),
        "password_hash": password_hash,
        "save_memories": 1,
        "reference_past_chats": 1,
        "created_at": time.time(),
    }
    with connect() as conn:
        conn.execute(
            "INSERT INTO users (id, email, name, password_hash, save_memories, "
            "reference_past_chats, created_at) VALUES (:id, :email, :name, :password_hash, "
            ":save_memories, :reference_past_chats, :created_at)",
            user,
        )
    return user


def get_user_by_email(email: str) -> dict[str, Any] | None:
    with connect() as conn:
        return _row(conn.execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),)).fetchone())


def get_user(user_id: str) -> dict[str, Any] | None:
    with connect() as conn:
        return _row(conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone())


def update_user_settings(user_id: str, *, save_memories: bool | None = None,
                         reference_past_chats: bool | None = None, name: str | None = None) -> None:
    fields, values = [], []
    if save_memories is not None:
        fields.append("save_memories = ?")
        values.append(int(save_memories))
    if reference_past_chats is not None:
        fields.append("reference_past_chats = ?")
        values.append(int(reference_past_chats))
    if name is not None:
        fields.append("name = ?")
        values.append(name.strip())
    if not fields:
        return
    with connect() as conn:
        conn.execute(f"UPDATE users SET {', '.join(fields)} WHERE id = ?", (*values, user_id))


# ---------------------------------------------------------------------------
# Conversations
# ---------------------------------------------------------------------------
def create_conversation(user_id: str, title: str) -> dict[str, Any]:
    now = time.time()
    conv = {"id": _new_id(), "user_id": user_id, "title": title, "created_at": now, "updated_at": now}
    with connect() as conn:
        conn.execute(
            "INSERT INTO conversations (id, user_id, title, created_at, updated_at) "
            "VALUES (:id, :user_id, :title, :created_at, :updated_at)",
            conv,
        )
    return get_conversation(user_id, conv["id"])  # type: ignore[return-value]


def get_conversation(user_id: str, conversation_id: str) -> dict[str, Any] | None:
    """Return a conversation only if it belongs to ``user_id``."""
    with connect() as conn:
        return _row(conn.execute(
            "SELECT * FROM conversations WHERE id = ? AND user_id = ?", (conversation_id, user_id)
        ).fetchone())


def list_conversations(user_id: str, query: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
    sql = "SELECT id, title, created_at, updated_at FROM conversations WHERE user_id = ?"
    params: list[Any] = [user_id]
    if query:
        like = f"%{query.strip()}%"
        sql += (" AND (title LIKE ? OR id IN (SELECT conversation_id FROM messages "
                "WHERE content LIKE ?))")
        params += [like, like]
    sql += " ORDER BY updated_at DESC LIMIT ?"
    params.append(limit)
    with connect() as conn:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]


def rename_conversation(user_id: str, conversation_id: str, title: str) -> bool:
    with connect() as conn:
        cur = conn.execute(
            "UPDATE conversations SET title = ? WHERE id = ? AND user_id = ?",
            (title.strip()[:120], conversation_id, user_id),
        )
        return cur.rowcount > 0


def delete_conversation(user_id: str, conversation_id: str) -> bool:
    with connect() as conn:
        cur = conn.execute("DELETE FROM conversations WHERE id = ? AND user_id = ?", (conversation_id, user_id))
        return cur.rowcount > 0


def touch_conversation(conversation_id: str) -> None:
    with connect() as conn:
        conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (time.time(), conversation_id))


def update_conversation_summary(conversation_id: str, summary: str, summarized_count: int) -> None:
    with connect() as conn:
        conn.execute(
            "UPDATE conversations SET summary = ?, summarized_count = ? WHERE id = ?",
            (summary, summarized_count, conversation_id),
        )


def update_conversation_recall(conversation_id: str, recall_text: str, embedding: bytes | None) -> None:
    with connect() as conn:
        conn.execute(
            "UPDATE conversations SET recall_text = ?, recall_embedding = ? WHERE id = ?",
            (recall_text, embedding, conversation_id),
        )


def conversations_with_recall(user_id: str, exclude_id: str | None = None) -> list[dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, title, recall_text, recall_embedding, updated_at FROM conversations "
            "WHERE user_id = ? AND recall_embedding IS NOT NULL AND id != ?",
            (user_id, exclude_id or ""),
        ).fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------
def add_message(conversation_id: str, role: str, content: str, kind: str = "text",
                meta: dict[str, Any] | None = None) -> dict[str, Any]:
    msg = {
        "id": _new_id(),
        "conversation_id": conversation_id,
        "role": role,
        "content": content,
        "kind": kind,
        "meta": json.dumps(meta or {}, ensure_ascii=False),
        "created_at": time.time(),
    }
    with connect() as conn:
        conn.execute(
            "INSERT INTO messages (id, conversation_id, role, content, kind, meta, created_at) "
            "VALUES (:id, :conversation_id, :role, :content, :kind, :meta, :created_at)",
            msg,
        )
    touch_conversation(conversation_id)
    return _decode_message(msg)


def _decode_message(msg: dict[str, Any]) -> dict[str, Any]:
    out = dict(msg)
    try:
        out["meta"] = json.loads(out.get("meta") or "{}")
    except (TypeError, json.JSONDecodeError):
        out["meta"] = {}
    return out


def list_messages(conversation_id: str) -> list[dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at, rowid", (conversation_id,)
        ).fetchall()
    return [_decode_message(dict(r)) for r in rows]


# ---------------------------------------------------------------------------
# Memories (layer 2)
# ---------------------------------------------------------------------------
def list_memories(user_id: str) -> list[dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, content, source, source_conversation_id, created_at FROM memories "
            "WHERE user_id = ? ORDER BY created_at", (user_id,)
        ).fetchall()
    return [dict(r) for r in rows]


def add_memory(user_id: str, content: str, source: str = "auto",
               source_conversation_id: str | None = None) -> dict[str, Any]:
    mem = {
        "id": _new_id(),
        "user_id": user_id,
        "content": content.strip(),
        "source": source,
        "source_conversation_id": source_conversation_id,
        "created_at": time.time(),
    }
    with connect() as conn:
        conn.execute(
            "INSERT INTO memories (id, user_id, content, source, source_conversation_id, created_at) "
            "VALUES (:id, :user_id, :content, :source, :source_conversation_id, :created_at)",
            mem,
        )
    mem.pop("user_id")
    return mem


def update_memory(user_id: str, memory_id: str, content: str) -> bool:
    with connect() as conn:
        cur = conn.execute(
            "UPDATE memories SET content = ? WHERE id = ? AND user_id = ?", (content.strip(), memory_id, user_id)
        )
        return cur.rowcount > 0


def delete_memory(user_id: str, memory_id: str) -> bool:
    with connect() as conn:
        cur = conn.execute("DELETE FROM memories WHERE id = ? AND user_id = ?", (memory_id, user_id))
        return cur.rowcount > 0


def clear_memories(user_id: str) -> int:
    with connect() as conn:
        cur = conn.execute("DELETE FROM memories WHERE user_id = ?", (user_id,))
        return cur.rowcount
