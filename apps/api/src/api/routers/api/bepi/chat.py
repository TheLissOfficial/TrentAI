"""El chat de El Bepi: una domanda in dialetto, 'na risposta in dialetto."""

from typing import Literal

from api.bepi.persona import build_system_prompt
from env.bepi import env as bepi_env
from fastapi import APIRouter, HTTPException
from mistralai.client.models import AssistantMessage, SystemMessage, UserMessage
from pydantic import BaseModel, Field
from utils.mistral import caller_mistral_client

MOUNT_PATH = "/api/bepi"

MAX_MESSAGE_CHARS = 4000
MAX_HISTORY_MESSAGES = 40

router = APIRouter(tags=["bepi"])


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=MAX_HISTORY_MESSAGES)
    name: str | None = Field(default=None, max_length=80)


class ChatResponse(BaseModel):
    reply: str
    model: str


def _sdk_messages(request: ChatRequest) -> list[SystemMessage | UserMessage | AssistantMessage]:
    messages: list[SystemMessage | UserMessage | AssistantMessage] = [
        SystemMessage(content=build_system_prompt(request.name))
    ]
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
    if not isinstance(content, str) or content.strip() == "":
        return None
    return content


@router.post(
    "",
    operation_id="bepi_chat",
    summary="Answer as El Bepi, the practical assistant speaking Trentino dialect",
)
async def chat(request: ChatRequest) -> ChatResponse:
    """Answer the last user message in Trentino dialect, with the history for context.

    The conversation is stateless: the caller sends the whole history every time, oldest
    first, and the caller's Mistral credential pays for the call.
    """
    client = caller_mistral_client()
    try:
        response = client.chat.complete(
            model=bepi_env.bepi_model,
            messages=_sdk_messages(request),
            temperature=bepi_env.bepi_temperature,
        )
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"The Mistral API refused the call: {error}") from error

    reply = _reply_text(response)
    if reply is None:
        raise HTTPException(status_code=502, detail="The Mistral API answered with no text.")

    return ChatResponse(reply=reply, model=bepi_env.bepi_model)
