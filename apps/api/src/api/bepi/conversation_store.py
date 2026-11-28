"""Persistent conversation storage.

The opaque access token is a bearer secret. Store it client-side and never log it.
Use a persistent writable volume and HTTPS in production.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

_DB_PATH = Path(os.getenv("BEPI_CONVERSATIONS_DB_PATH", "./data/bepi_conversations.sqlite3"))


def _connect() -> sqlite3.Connection:
    _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(_DB_PATH, timeout=20)
    db.execute("""CREATE TABLE IF NOT EXISTS conversations (
        id TEXT PRIMARY KEY, token_hash TEXT NOT NULL, title TEXT NOT NULL,
        messages TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL
    )""")
    return db


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_conversation() -> dict[str, str]:
    conversation_id = str(uuid.uuid4())
    token = secrets.token_urlsafe(32)
    now = time.time()
    with _connect() as db:
        db.execute(
            "INSERT INTO conversations VALUES (?, ?, ?, ?, ?, ?)",
            (conversation_id, _hash(token), "Nova conversazion", "[]", now, now),
        )
    return {"id": conversation_id, "access_token": token, "title": "Nova conversazion"}


def _authorize(db: sqlite3.Connection, conversation_id: str, token: str) -> sqlite3.Row | tuple | None:
    db.row_factory = sqlite3.Row
    row = db.execute(
        "SELECT id, token_hash, title, messages, created_at, updated_at FROM conversations WHERE id = ?",
        (conversation_id,),
    ).fetchone()
    if row is None or not secrets.compare_digest(row["token_hash"], _hash(token)):
        return None
    return row


def get_conversation(conversation_id: str, token: str) -> dict[str, Any] | None:
    with _connect() as db:
        row = _authorize(db, conversation_id, token)
        if row is None:
            return None
        return {
            "id": row["id"], "title": row["title"],
            "messages": json.loads(row["messages"]),
            "created_at": row["created_at"], "updated_at": row["updated_at"],
        }


def save_messages(conversation_id: str, token: str, messages: list[dict[str, str]]) -> bool:
    with _connect() as db:
        row = _authorize(db, conversation_id, token)
        if row is None:
            return False
        title = next((m["content"][:72] for m in messages if m["role"] == "user"), row["title"])
        db.execute(
            "UPDATE conversations SET title = ?, messages = ?, updated_at = ? WHERE id = ?",
            (title, json.dumps(messages, ensure_ascii=False), time.time(), conversation_id),
        )
        return True


def delete_conversation(conversation_id: str, token: str) -> bool:
    with _connect() as db:
        row = _authorize(db, conversation_id, token)
        if row is None:
            return False
        db.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        return True
