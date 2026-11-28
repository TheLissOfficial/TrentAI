from api.bepi import conversation_store


def test_conversation_token_controls_read_update_and_delete(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(conversation_store, "_DB_PATH", tmp_path / "conversations.sqlite3")

    created = conversation_store.create_conversation()
    assert len(created["access_token"]) >= 32
    assert conversation_store.get_conversation(created["id"], "wrong-token") is None
    assert conversation_store.get_conversation(created["id"], created["access_token"])["messages"] == []

    messages = [{"role": "user", "content": "Bon dì"}, {"role": "assistant", "content": "Bon dì!"}]
    assert conversation_store.save_messages(created["id"], created["access_token"], messages)
    stored = conversation_store.get_conversation(created["id"], created["access_token"])
    assert stored["messages"] == messages
    assert stored["title"] == "Bon dì"

    assert not conversation_store.delete_conversation(created["id"], "wrong-token")
    assert conversation_store.delete_conversation(created["id"], created["access_token"])
    assert conversation_store.get_conversation(created["id"], created["access_token"]) is None
