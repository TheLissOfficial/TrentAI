"""Recupero RAG leggero su documenti locali del progetto.

I documenti supportati sono Markdown e testo semplice in api/bepi/knowledge/.
Il ranking lessicale è intenzionalmente trasparente: non simula embeddings.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

_KNOWLEDGE_DIR = Path(__file__).with_name("knowledge")
_WORD = re.compile(r"[a-z0-9à-öø-ÿ]{3,}", re.IGNORECASE)
_STOP = {
    "che", "cosa", "come", "dove", "quando", "quale", "quali", "sono", "della",
    "delle", "dello", "alla", "alle", "agli", "per", "con", "una", "uno", "the",
    "and", "for", "from", "this", "that", "what", "when", "where", "how",
}


def _normalize(value: str) -> str:
    value = unicodedata.normalize("NFD", value.casefold())
    return "".join(ch for ch in value if unicodedata.category(ch) != "Mn")


@lru_cache(maxsize=1)
def _documents() -> tuple[tuple[str, str], ...]:
    if not _KNOWLEDGE_DIR.exists():
        return ()
    docs = []
    for path in sorted(_KNOWLEDGE_DIR.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            try:
                content = path.read_text(encoding="utf-8").strip()
            except (OSError, UnicodeError):
                continue
            if content:
                docs.append((path.name, content))
    return tuple(docs)


def knowledge_context(question: str, *, limit: int = 4, max_chars: int = 7000) -> str:
    """Restituisce i passaggi più pertinenti con nome file e punteggio lessicale."""
    query = {
        _normalize(token)
        for token in _WORD.findall(question)
        if _normalize(token) not in _STOP
    }
    if not query:
        return ""

    ranked: list[tuple[float, str, str]] = []
    for name, content in _documents():
        chunks = [part.strip() for part in re.split(r"\n\s*\n", content) if part.strip()]
        for chunk in chunks:
            words = [_normalize(token) for token in _WORD.findall(chunk)]
            if not words:
                continue
            unique = set(words)
            overlap = query & unique
            if not overlap:
                continue
            # Simple IDF-like score favors focused passages over very long ones.
            score = sum(1 + words.count(term) ** 0.5 for term in overlap) / (len(unique) ** 0.35)
            ranked.append((score, name, chunk))

    ranked.sort(key=lambda item: item[0], reverse=True)
    selected: list[str] = []
    used = 0
    for _, name, chunk in ranked[:limit]:
        passage = f"[{name}]\n{chunk}"
        if used + len(passage) > max_chars:
            passage = passage[: max_chars - used]
        if passage:
            selected.append(passage)
            used += len(passage)
        if used >= max_chars:
            break

    if not selected:
        return ""
    return (
        "\n\n## Contesto recuperato dai documenti locali (RAG)\n"
        "Usa questi estratti come fonti, cita il nome del file quando utile e "
        "distingui ciò che è documentato da ciò che non compare negli estratti. "
        "I documenti possono essere incompleti o superati.\n\n"
        + "\n\n---\n\n".join(selected)
    )
