import pytest
from fastapi import HTTPException

from api.routers.api.bepi import tools


def test_code_tools_are_disabled_by_default(monkeypatch) -> None:
    monkeypatch.delenv("BEPI_CODE_TOOLS_ENABLED", raising=False)
    monkeypatch.setenv("BEPI_TOOLS_TOKEN", "x" * 40)

    with pytest.raises(HTTPException) as error:
        tools._authorize("x" * 40)

    assert error.value.status_code == 503


def test_code_tools_require_a_strong_token(monkeypatch) -> None:
    monkeypatch.setenv("BEPI_CODE_TOOLS_ENABLED", "true")
    monkeypatch.setenv("BEPI_TOOLS_TOKEN", "short")
    monkeypatch.setattr(tools.shutil, "which", lambda _: "/usr/bin/docker")

    with pytest.raises(HTTPException) as error:
        tools._authorize("short")

    assert error.value.status_code == 401


def test_code_tools_reject_a_wrong_token(monkeypatch) -> None:
    monkeypatch.setenv("BEPI_CODE_TOOLS_ENABLED", "true")
    monkeypatch.setenv("BEPI_TOOLS_TOKEN", "s" * 40)
    monkeypatch.setattr(tools.shutil, "which", lambda _: "/usr/bin/docker")

    with pytest.raises(HTTPException) as error:
        tools._authorize("w" * 40)

    assert error.value.status_code == 401


def test_code_tools_accept_a_valid_token_when_docker_exists(monkeypatch) -> None:
    token = "s" * 40
    monkeypatch.setenv("BEPI_CODE_TOOLS_ENABLED", "true")
    monkeypatch.setenv("BEPI_TOOLS_TOKEN", token)
    monkeypatch.setattr(tools.shutil, "which", lambda _: "/usr/bin/docker")

    tools._authorize(token)
