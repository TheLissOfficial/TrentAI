"""Code execution in short-lived Docker containers with no network or host mounts.

The endpoints stay disabled unless BEPI_CODE_TOOLS_ENABLED=true and a strong
BEPI_TOOLS_TOKEN is configured. Never expose them publicly without an auth proxy.
"""

from __future__ import annotations

import asyncio
import hmac
import os
import secrets
import shutil
from typing import Literal

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix="/tools", tags=["bepi-tools"])
_MAX_CODE_CHARS = 12_000
_MAX_OUTPUT_CHARS = 8_000
_TIMEOUT_SECONDS = 8
_slots = asyncio.Semaphore(2)


class CodeRequest(BaseModel):
    code: str = Field(min_length=1, max_length=_MAX_CODE_CHARS)


class CodeResponse(BaseModel):
    language: Literal["python", "javascript"]
    stdout: str
    stderr: str
    exit_code: int | None
    timed_out: bool
    runtime_ms: int


def _authorize(token: str | None) -> None:
    expected = os.getenv("BEPI_TOOLS_TOKEN", "")
    if os.getenv("BEPI_CODE_TOOLS_ENABLED", "false").casefold() != "true":
        raise HTTPException(status_code=503, detail="Code tools are disabled.")
    if len(expected) < 32 or token is None or not hmac.compare_digest(token, expected):
        raise HTTPException(status_code=401, detail="A valid tools token is required.")
    if shutil.which("docker") is None:
        raise HTTPException(status_code=503, detail="Docker is not installed on the API host.")


async def _stop_container(name: str) -> None:
    """Ask the Docker daemon to stop the container even if the client timed out."""
    try:
        stopper = await asyncio.create_subprocess_exec(
            "docker", "kill", name,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await asyncio.wait_for(stopper.wait(), timeout=2)
    except (OSError, TimeoutError):
        pass


async def _run(language: Literal["python", "javascript"], source: str) -> CodeResponse:
    container_name = f"bepi-code-{secrets.token_hex(8)}"
    if language == "python":
        image = os.getenv("BEPI_PYTHON_IMAGE", "python:3.12-alpine")
        command = ["python", "-I", "-"]
    else:
        image = os.getenv("BEPI_NODE_IMAGE", "node:22-alpine")
        command = ["node", "--disable-proto=throw", "-"]

    docker_command = [
        "docker", "run", "--rm", "--interactive", "--name", container_name,
        "--network=none",
        "--memory=128m", "--memory-swap=128m",
        "--cpus=0.5", "--pids-limit=32",
        "--read-only",
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=16m",
        "--security-opt=no-new-privileges",
        "--cap-drop=ALL",
        "--user=65534:65534",
        image, *command,
    ]

    loop = asyncio.get_running_loop()
    started = loop.time()
    async with _slots:
        try:
            process = await asyncio.create_subprocess_exec(
                *docker_command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as error:
            raise HTTPException(status_code=503, detail="Could not start the Docker sandbox.") from error

        async def read_bounded(stream: asyncio.StreamReader) -> bytes:
            collected = bytearray()
            while chunk := await stream.read(1024):
                remaining = _MAX_OUTPUT_CHARS - len(collected)
                if remaining > 0:
                    collected.extend(chunk[:remaining])
                if len(chunk) > remaining:
                    # Stop a process that tries to flood the API with output.
                    if process.returncode is None:
                        await _stop_container(container_name)
            return bytes(collected)

        stdout_task = asyncio.create_task(read_bounded(process.stdout))
        stderr_task = asyncio.create_task(read_bounded(process.stderr))
        timed_out = False
        try:
            process.stdin.write(source.encode("utf-8"))
            await process.stdin.drain()
            process.stdin.close()
            await asyncio.wait_for(process.wait(), timeout=_TIMEOUT_SECONDS)
        except TimeoutError:
            timed_out = True
            await _stop_container(container_name)
            process.kill()
            await process.wait()
        except (BrokenPipeError, ConnectionResetError):
            await process.wait()
        stdout, stderr = await asyncio.gather(stdout_task, stderr_task)

    return CodeResponse(
        language=language,
        stdout=stdout.decode("utf-8", errors="replace")[:_MAX_OUTPUT_CHARS],
        stderr=stderr.decode("utf-8", errors="replace")[:_MAX_OUTPUT_CHARS],
        exit_code=process.returncode,
        timed_out=timed_out,
        runtime_ms=round((loop.time() - started) * 1000),
    )


@router.post("/python", response_model=CodeResponse, operation_id="bepi_run_python")
async def run_python(
    request: CodeRequest,
    x_tools_token: str | None = Header(default=None),
) -> CodeResponse:
    """Execute a short Python snippet in a disposable, network-isolated container."""
    _authorize(x_tools_token)
    return await _run("python", request.code)


@router.post("/javascript", response_model=CodeResponse, operation_id="bepi_run_javascript")
async def run_javascript(
    request: CodeRequest,
    x_tools_token: str | None = Header(default=None),
) -> CodeResponse:
    """Execute a short JavaScript snippet in a disposable, network-isolated container."""
    _authorize(x_tools_token)
    return await _run("javascript", request.code)
