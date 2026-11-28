from pathlib import Path

from api.bepi import retrieval


def test_knowledge_context_returns_relevant_named_passage(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "trasporti.md").write_text(
        "# Autobus\n\nGli autobus urbani collegano Trento con i sobborghi.\n\n"
        "Il castello è visitabile nei fine settimana.",
        encoding="utf-8",
    )
    monkeypatch.setattr(retrieval, "_KNOWLEDGE_DIR", tmp_path)
    retrieval._documents.cache_clear()

    result = retrieval.knowledge_context("Come funzionano gli autobus a Trento?")

    assert "[trasporti.md]" in result
    assert "autobus urbani" in result
    assert "castello" not in result
    retrieval._documents.cache_clear()


def test_knowledge_context_is_empty_when_no_passage_matches(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "note.txt").write_text("Il castello è antico.", encoding="utf-8")
    monkeypatch.setattr(retrieval, "_KNOWLEDGE_DIR", tmp_path)
    retrieval._documents.cache_clear()

    assert retrieval.knowledge_context("orari autobus") == ""
    retrieval._documents.cache_clear()
