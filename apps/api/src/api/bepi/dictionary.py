"""Recupero lessicale dal Vocabolario Trentino-Italiano del 1904."""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

_VOCAB_PATH = Path(__file__).with_name("vocab.json")
_STOP = {
    "che", "cossa", "cosa", "come", "si", "dis", "dice", "dir", "vol", "vuol",
    "dire", "significa", "parola", "parole", "dialetto", "trentino", "italiano",
    "vocabolario", "dizionario", "traduci", "tradurre", "per", "con", "una",
    "uno", "gli", "della", "delle", "dello", "alla", "alle", "sono", "come",
}


def _normalize(value: str) -> str:
    value = unicodedata.normalize("NFD", value.casefold())
    value = "".join(ch for ch in value if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^a-z0-9]+", "", value)


@lru_cache(maxsize=1)
def _entries() -> tuple[dict[str, str], ...]:
    try:
        raw = json.loads(_VOCAB_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ()
    return tuple(
        {"trentino": str(item["t"]), "italiano": str(item["i"])}
        for item in raw
        if isinstance(item, dict) and item.get("t") and item.get("i")
    )


def dictionary_context(question: str, limit: int = 6) -> str:
    """Trova voci pertinenti e le restituisce come contesto, senza inventare traduzioni."""
    tokens = {
        _normalize(token)
        for token in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ'’]{3,}", question)
        if _normalize(token) not in _STOP
    }
    if not tokens:
        return ""

    matches: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for entry in _entries():
        trentino = _normalize(entry["trentino"])
        italiano = _normalize(entry["italiano"])
        if not any(token == trentino or token == italiano for token in tokens):
            continue
        key = (trentino, italiano)
        if key not in seen:
            seen.add(key)
            matches.append(entry)
        if len(matches) >= limit:
            break

    if not matches:
        return ""
    lines = [
        f'- "{item["trentino"]}" = "{item["italiano"]}"'
        for item in matches
    ]
    return (
        "\n\n## Voci pertinenti del Vocabolario Trentino-Italiano (1904)\n"
        "Usale come fonte lessicale storica: rispettane il significato, ma non "
        "spacciare una voce antica per uso moderno certo. Se il contesto non basta, "
        "dichiara l'incertezza in dialetto.\n" + "\n".join(lines)
    )
