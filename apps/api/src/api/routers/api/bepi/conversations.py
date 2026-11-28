"""Endpoints for token-protected persistent conversation history."""
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from api.bepi.conversation_store import (
    create_conversation,
    delete_conversation,
    get_conversation,
)

router = APIRouter(tags=["bepi-conversations"])


class ConversationCreated(BaseModel):
    id: str
    access_token: str
    title: str


class ConversationDetail(BaseModel):
    id: str
    title: str
    messages: list[dict[str, str]]
    created_at: float
    updated_at: float


@router.post("", response_model=ConversationCreated, operation_id="bepi_create_conversation")
async def create() -> ConversationCreated:
    """Create a conversation and return its one-time bearer token."""
    return ConversationCreated(**create_conversation())


@router.get(
    "/{conversation_id}",
    response_model=ConversationDetail,
    operation_id="bepi_get_conversation",
)
async def get(
    conversation_id: str,
    x_conversation_token: str = Header(min_length=32),
) -> ConversationDetail:
    conversation = get_conversation(conversation_id, x_conversation_token)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversazion no trovada o token no valido.")
    return ConversationDetail(**conversation)


@router.delete("/{conversation_id}", operation_id="bepi_delete_conversation")
async def delete(
    conversation_id: str,
    x_conversation_token: str = Header(min_length=32),
) -> dict[str, bool]:
    if not delete_conversation(conversation_id, x_conversation_token):
        raise HTTPException(status_code=404, detail="Conversazion no trovada o token no valido.")
    return {"deleted": True}
