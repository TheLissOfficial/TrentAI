"""El chat di El Bepi, con tool calling controllato e RAG."""

import json
import os
import shutil
from typing import Literal

from api.bepi.dictionary import dictionary_context
from api.bepi.persona import build_system_prompt
from api.bepi.retrieval import knowledge_context
from api.bepi.semantic_retrieval import semantic_knowledge_context
from api.bepi.conversation_store import get_conversation, save_messages
from api.routers.api.bepi.tools import _run
from env.bepi import env as bepi_env
from fastapi import APIRouter, HTTPException
from mistralai.client.models import AssistantMessage, SystemMessage, UserMessage
from pydantic import BaseModel, Field
from utils.mistral import caller_mistral_client

MOUNT_PATH = "/api/bepi"
MAX_MESSAGE_CHARS = 4000
MAX_HISTORY_MESSAGES = 40
MAX_TOOL_ROUNDS = 4
router = APIRouter(tags=["bepi"])


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=MAX_HISTORY_MESSAGES)
    name: str | None = Field(default=None, max_length=80)
    conversation_id: str | None = Field(default=None, max_length=64)
    conversation_token: str | None = Field(default=None, min_length=32, max_length=128)


class ChatResponse(BaseModel):
    reply: str
    model: str
    tools_used: list[str] = Field(default_factory=list)


_TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Esegue un breve calcolo o script Python isolato. Usalo solo se serve davvero eseguire codice.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "Codice Python da eseguire"}},
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_javascript",
            "description": "Esegue un breve script JavaScript/Node isolato. Usalo solo se serve davvero eseguire codice.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "Codice JavaScript da eseguire"}},
                "required": ["code"],
            },
        },
    },
]


def _sdk_messages(request: ChatRequest, client: object | None = None) -> list:
    last_user_message = next(
        (message.content for message in reversed(request.messages) if message.role == "user"),
        "",
    )
    system_prompt = build_system_prompt(request.name)
    system_prompt += dictionary_context(last_user_message)
    if client is not None:\n        try:\n            system_prompt += semantic_knowledge_context(last_user_message, client)\n        except Exception:\n            system_prompt += knowledge_context(last_user_message)\n    else:\n        system_prompt += knowledge_context(last_user_message)\n    messages: list = [SystemMessage(content=system_prompt)]
    for message in request.messages:
        if message.role == "user":
            messages.append(UserMessage(content=message.content))
        else:
            messages.append(AssistantMessage(content=message.content))
    return messages


def _reply_text(response: object) -> str | None:
    choices = getattr(response, "choices", None)
    if not choices:
        return None
    content = getattr(choices[0].message, "content", None)
    if isinstance(content, str) and content.strip():
        return content
    return None


def _tool_message(message: object) -> dict:
    if hasattr(message, "model_dump"):
        return message.model_dump(exclude_unset=True, exclude_none=True)
    return {
        "role": "assistant",
        "content": getattr(message, "content", "") or "",
        "tool_calls": getattr(message, "tool_calls", None) or [],
    }


async def _complete_with_tools(client: object, messages: list) -> tuple[str | None, list[str]]:
    """The model proposes calls; this server validates and executes only two allowlisted tools."""
    enabled = (
        os.getenv("BEPI_CODE_TOOLS_ENABLED", "false").casefold() == "true"
        and shutil.which("docker") is not None
    )
    tools = _TOOL_DEFINITIONS if enabled else None
    used: list[str] = []

    for _ in range(MAX_TOOL_ROUNDS + 1):
        kwargs = {
            "model": bepi_env.bepi_model,
            "messages": messages,
            "temperature": bepi_env.bepi_temperature,
        }
        if tools:
            kwargs.update({"tools": tools, "tool_choice": "auto", "parallel_tool_calls": False})
        response = client.chat.complete(**kwargs)
        choice = response.choices[0]
        assistant = choice.message
        calls = getattr(assistant, "tool_calls", None) or []
        if not calls:
            return _reply_text(response), used
        if not enabled:
            return _reply_text(response) or "No poso eseguir codice: i strumenti l'è disativadi.", used

        messages.append(_tool_message(assistant))
        for call in calls:
            name = call.function.name
            if name not in {"run_python", "run_javascript"}:
                result = {"error": "Tool non autorizzato."}
            else:
                try:
                    raw = call.function.arguments
                    args = json.loads(raw) if isinstance(raw, str) else raw
                    if not isinstance(args, dict) or set(args) != {"code"} or not isinstance(args["code"], str):
                        raise ValueError("Argomenti non validi")
                    execution = await _run(
                        "python" if name == "run_python" else "javascript",
                        args["code"],
                    )
                    result = execution.model_dump()
                    used.append(name)
                except (ValueError, TypeError, json.JSONDecodeError) as error:
                    result = {"error": f"Argomenti non validi: {error}"}
                except Exception:
                    result = {"error": "Esecuzione non riuscita; nessun dettaglio interno disponibile."}
            messages.append({
                "role": "tool",
                "name": name,
                "tool_call_id": call.id,
                "content": json.dumps(result, ensure_ascii=False),
            })
    return "Ho raggiunto il limite di passaggi degli strumenti. Riformula la richiesta.", used


@router.post(
    "",
    operation_id="bepi_chat",
    summary="Answer as El Bepi using conversation history, dictionary, RAG and optional tools",
)
async def chat(request: ChatRequest) -> ChatResponse:
    if request.conversation_id is not None:
        if request.conversation_token is None or get_conversation(request.conversation_id, request.conversation_token) is None:
            raise HTTPException(status_code=404, detail="Conversazion no trovada o token no valido.")
    client = caller_mistral_client()
    try:
        reply, tools_used = await _complete_with_tools(client, _sdk_messages(request, client))
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"The Mistral API refused the call: {error}") from error

    if not reply:
        raise HTTPException(status_code=502, detail="The Mistral API answered with no text.")
    if request.conversation_id and request.conversation_token:\n        saved = [message.model_dump() for message in request.messages]\n        saved.append({"role": "assistant", "content": reply})\n        if not save_messages(request.conversation_id, request.conversation_token, saved):\n            raise HTTPException(status_code=404, detail="Conversazion no trovada o token no valido.")\n    return ChatResponse(reply=reply, model=bepi_env.bepi_model, tools_used=tools_used)
