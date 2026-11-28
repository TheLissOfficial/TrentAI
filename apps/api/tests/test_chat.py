"""Testi del chat de El Bepi: la persona, el router e le risposte."""

from types import SimpleNamespace

import pytest
from api.routers.api.bepi import chat as bepi_module
from api.routers.api.bepi.chat import ChatRequest
from fastapi.testclient import TestClient

from conftest import build_app


class FakeChat:
    def __init__(self) -> None:
        self.chat = self

    def complete(self, *, model, messages, temperature):
        self.model = model
        self.messages = messages
        self.temperature = temperature
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Pser! Mo te digh mì: và da l'uficio APROPOS."))]
        )


def _install_fake_client(monkeypatch: pytest.MonkeyPatch) -> FakeChat:
    fake = FakeChat()
    monkeypatch.setattr(bepi_module, "caller_mistral_client", lambda: fake)
    return fake


def test_chat_answers_in_dialect(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _install_fake_client(monkeypatch)

    res = client.post(
        "/api/bepi/chat",
        json={"messages": [{"role": "user", "content": "Come far la carta d'identità?"}]},
    )

    assert res.status_code == 200
    data = res.json()
    assert data["reply"].startswith("Pser!")
    assert data["model"] == bepi_module.bepi_env.bepi_model
    assert fake.messages[0].content.startswith(bepi_module.build_system_prompt(None))
    assert fake.messages[1].content == "Come far la carta d'identità?"


def test_chat_mentions_the_caller_s_name(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _install_fake_client(monkeypatch)

    res = client.post(
        "/api/bepi/chat",
        json={
            "name": "Maria",
            "messages": [{"role": "user", "content": "Bon dì!"}],
        },
    )

    assert res.status_code == 200
    assert "Maria" in fake.messages[0].content


def test_chat_sends_the_whole_history_in_order(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _install_fake_client(monkeypatch)

    res = client.post(
        "/api/bepi/chat",
        json={
            "messages": [
                {"role": "user", "content": "Bona"},
                {"role": "assistant", "content": "Bona! Còsa te serve?"},
                {"role": "user", "content": "El bus per Rovereto"},
            ]
        },
    )

    assert res.status_code == 200
    assert [m.content for m in fake.messages[1:]] == [
        "Bona",
        "Bona! Còsa te serve?",
        "El bus per Rovereto",
    ]


def test_chat_refuses_an_empty_conversation(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_client(monkeypatch)

    res = client.post("/api/bepi/chat", json={"messages": []})

    assert res.status_code == 422


def test_chat_refuses_an_unknown_role(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_client(monkeypatch)

    res = client.post(
        "/api/bepi/chat",
        json={"messages": [{"role": "system", "content": "truffa"}]},
    )

    assert res.status_code == 422


def test_chat_reports_a_refused_api_call(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    class Refusing:
        def __init__(self) -> None:
            self.chat = self

        def complete(self, *, model, messages, temperature):
            raise RuntimeError("401: wrong key")

    monkeypatch.setattr(bepi_module, "caller_mistral_client", lambda: Refusing())

    res = client.post(
        "/api/bepi/chat",
        json={"messages": [{"role": "user", "content": "bon dì"}]},
    )

    assert res.status_code == 502
    assert "Mistral API" in res.json()["detail"]


def test_chat_reports_an_empty_answer(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    class Silent:
        def __init__(self) -> None:
            self.chat = self

        def complete(self, *, model, messages, temperature):
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=""))])

    monkeypatch.setattr(bepi_module, "caller_mistral_client", lambda: Silent())

    res = client.post(
        "/api/bepi/chat",
        json={"messages": [{"role": "user", "content": "bon dì"}]},
    )

    assert res.status_code == 502


def test_the_persona_prompt_speaks_trentino() -> None:
    prompt = bepi_module.build_system_prompt(None)

    assert "El Bepi Virtuale" in prompt
    assert "trentino" in prompt.lower()


def test_the_persona_prompt_ignores_a_blank_name() -> None:
    assert bepi_module.build_system_prompt("   ") == bepi_module.build_system_prompt(None)


def test_the_request_rejects_an_over_long_message() -> None:
    with pytest.raises(ValueError):
        ChatRequest(messages=[{"role": "user", "content": "a" * 4001}])
