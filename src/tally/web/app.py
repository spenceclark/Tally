"""A small web front end for the assistant: a JSON API plus one chat page.

    uv run tally serve            # then open http://127.0.0.1:8000

The API is a thin layer over `tally.chat.ask`, so the web chat and `tally ask` share one
conversation store: a chat started in either one shows up in both.

    GET  /                                  the chat page (static/index.html)
    GET  /healthz                           liveness check (for the Docker HEALTHCHECK)
    GET  /api/conversations                 stored conversations, most recent first
    POST /api/conversations                 a fresh conversation id (stored on its first message)
    GET  /api/conversations/{id}            its messages, as user/assistant turns
    POST /api/conversations/{id}/messages   ask the assistant, get the reply

`create_app()` sets up Logfire *before* importing the app modules, for the same reason cli.py
imports them lazily: `instrument_pydantic` only sees models defined after it runs.
"""

import contextlib
import uuid
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

import logfire
from fastapi import FastAPI, HTTPException
from fastapi import Path as PathParam
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from pydantic_ai import (
    ModelMessage,
    ModelRequest,
    RunUsage,
    TextPart,
    UnexpectedModelBehavior,
    UserPromptPart,
)
from pydantic_ai.conversation_store import ConversationConflict
from pydantic_ai_harness.conversation_store import SqliteConversationStore

from tally.observability import setup_observability
from tally.settings import get_settings

INDEX_PAGE = Path(__file__).parent / "static" / "index.html"
TITLE_LENGTH = 60

type ConversationId = Annotated[
    str, PathParam(pattern=r"^[A-Za-z0-9_-]{1,64}$", description="e.g. 'ski' or 'chat-1a2b3c4d'")
]


class ConversationSummary(BaseModel):
    """One row of the sidebar."""

    id: str
    title: str | None
    updated_at: datetime | None
    requests: int = Field(description="Model requests across the whole conversation")


class ChatTurn(BaseModel):
    """One chat bubble: what the user asked, or the assistant's reply."""

    role: Literal["user", "assistant"]
    text: str


class ConversationDetail(BaseModel):
    id: str
    title: str | None
    turns: list[ChatTurn]


class NewConversation(BaseModel):
    id: str


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class Reply(BaseModel):
    reply: str
    requests: int = Field(description="Model requests this turn took, sub-agents included")


def chat_turns(messages: Sequence[ModelMessage]) -> list[ChatTurn]:
    """The conversation as chat bubbles.

    A stored conversation also holds the assistant's tool calls (`delegate_task`) and their
    results. A chat UI only wants the user's prompts and the assistant's final text, so keep
    those and, between two prompts, only the last thing the assistant said.
    """
    turns: list[ChatTurn] = []
    for message in messages:
        if isinstance(message, ModelRequest):
            turns.extend(
                ChatTurn(role="user", text=part.content)
                for part in message.parts
                if isinstance(part, UserPromptPart) and isinstance(part.content, str)
            )
            continue
        text = "".join(part.content for part in message.parts if isinstance(part, TextPart))
        if not text.strip():
            continue  # a response that only called tools
        if turns and turns[-1].role == "assistant":
            turns[-1] = ChatTurn(role="assistant", text=text)
        else:
            turns.append(ChatTurn(role="assistant", text=text))
    return turns


def _short_title(question: str) -> str:
    line = " ".join(question.split())
    return line if len(line) <= TITLE_LENGTH else line[: TITLE_LENGTH - 1].rstrip() + "…"


def create_app(
    *, store: SqliteConversationStore | None = None, observability: bool = True
) -> FastAPI:
    """Build the app. Tests pass their own `store` and `observability=False`."""
    if observability:
        get_settings().export_provider_keys()
        setup_observability()

    from tally.chat import ask, open_store  # after Logfire: see the module docstring

    conversations = store if store is not None else open_store()
    app = FastAPI(title="Tally", description="Chat with the Tally assistant.")
    if observability:
        # The container's health check calls /healthz every 30s; keep it out of the traces.
        logfire.instrument_fastapi(app, excluded_urls="/healthz")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(INDEX_PAGE)

    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> dict[str, str]:
        """For Docker's HEALTHCHECK: the app is up and serving."""
        return {"status": "ok"}

    @app.get("/api/conversations")
    async def list_conversations() -> list[ConversationSummary]:
        return [
            ConversationSummary(
                id=record.conversation_id,
                title=record.title,
                updated_at=record.updated_at,
                requests=record.usage.requests,
            )
            for record in await conversations.list_conversations(limit=100)
        ]

    @app.post("/api/conversations", status_code=201)
    async def new_conversation() -> NewConversation:
        return NewConversation(id=f"chat-{uuid.uuid4().hex[:8]}")

    @app.get("/api/conversations/{conversation_id}")
    async def get_conversation(conversation_id: ConversationId) -> ConversationDetail:
        conversation = await conversations.load(conversation_id)
        if conversation is None:
            raise HTTPException(404, f"No conversation called {conversation_id!r}")
        record = await conversations.read_record(conversation_id)
        return ConversationDetail(
            id=conversation_id,
            title=record.title if record is not None else None,
            turns=chat_turns(conversation.messages),
        )

    @app.post("/api/conversations/{conversation_id}/messages")
    async def post_message(conversation_id: ConversationId, body: Question) -> Reply:
        earlier = await conversations.load(conversation_id)
        before = earlier.usage if earlier is not None else RunUsage()
        try:
            result = await ask(conversations, body.question, conversation_id=conversation_id)
        except ConversationConflict as exc:
            raise HTTPException(
                409, "This conversation changed while you were asking. Reload it and try again."
            ) from exc
        except UnexpectedModelBehavior as exc:
            raise HTTPException(502, f"The assistant couldn't produce an answer: {exc}") from exc

        # Title new conversations with their first question. `expected_title=None` means "only
        # if it has no title yet", so a title set elsewhere is never replaced.
        record = await conversations.read_record(conversation_id)
        if record is not None and record.title is None:
            with contextlib.suppress(ConversationConflict):
                await conversations.update(
                    conversation_id, title=_short_title(body.question), expected_title=None
                )

        # `result.usage` is the conversation's running total (see cli.py `_ask`).
        return Reply(reply=result.output, requests=(result.usage - before).requests)

    return app
