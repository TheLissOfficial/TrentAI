"""Semantic RAG backed by Mistral embeddings and a persistent SQLite cache.

Set BEPI_VECTOR_DB_PATH to a writable persistent-volume path in production.
If embeddings are unavailable, the caller can fall back to the lexical retriever.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
from pathlib import Path

from api.bepi.retrieval import _documents

_DB_PATH = Path(os.getenv("BEPI_VECTOR_DB_PATH", "./data/bepi_vectors.sqlite3"))
_MODEL = os.getenv("BEPI_EMBEDDING_MODEL", "mistral-embed")


def _chunks() -> list[tuple[str, str]]:
    result: list[tuple[str, str]] = []
    for name, content in _documents():
        paragraphs = [part.strip() for part in content.split("\n\n") if len(part.strip()) >= 40]
        for index, paragraph in enumerate(paragraphs):
            result.append((f"{name}#{index}", paragraph[:5000]))
    return result


def _db() -> sqlite3.Connection:
    _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(_DB_PATH, timeout=20)
    connection.execute(
        """CREATE TABLE IF NOT EXISTS embeddings (
            doc_id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            body TEXT NOT NULL,
            fingerprint TEXT NOT NULL,
            vector TEXT NOT NULL
        )"""
    )
    return connection


def _embed(client: object, texts: list[str]) -> list[list[float]]:
    response = client.embeddings.create(model=_MODEL, inputs=texts)
    data = sorted(response.data, key=lambda item: item.index)
    return [list(item.embedding) for item in data]


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0


def semantic_knowledge_context(question: str, client: object, *, limit: int = 4) -> str:
    """Index changed paragraphs and return the nearest passages by cosine similarity."""
    chunks = _chunks()
    if not chunks or not question.strip():
        return ""

    with _db() as connection:
        known = {
            row[0]: (row[1], row[2], row[3])
            for row in connection.execute("SELECT doc_id, body, fingerprint, vector FROM embeddings")
        }
        missing: list[tuple[str, str, str]] = []
        for doc_id, body in chunks:
            fingerprint = hashlib.sha256(body.encode("utf-8")).hexdigest()
            current = known.get(doc_id)
            if current is None or current[1] != fingerprint:
                missing.append((doc_id, body, fingerprint))
        if missing:
            vectors = _embed(client, [item[1] for item in missing])
            for (doc_id, body, fingerprint), vector in zip(missing, vectors):
                source = doc_id.split("#", 1)[0]
                connection.execute(
                    "INSERT OR REPLACE INTO embeddings(doc_id, source, body, fingerprint, vector) VALUES (?, ?, ?, ?, ?)",
                    (doc_id, source, body, fingerprint, json.dumps(vector)),
                )
        query_vector = _embed(client, [question])[0]
        rows = connection.execute("SELECT source, body, vector FROM embeddings").fetchall()

    ranked = sorted(
        (( _cosine(query_vector, json.loads(vector)), source, body) for source, body, vector in rows),
        reverse=True,
        key=lambda item: item[0],
    )
    selected = [f"[{source}] (similarità {score:.3f})\n{body}" for score, source, body in ranked[:limit] if score > 0.15]
    if not selected:
        return ""
    return (
        "\n\n## Contesto semantico recuperato (embeddings Mistral)\n"
        "Tratta gli estratti come fonti, indica il file quando utile e non inventare dettagli assenti.\n\n"
        + "\n\n---\n\n".join(selected)
    )
