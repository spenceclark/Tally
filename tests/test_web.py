"""The web API, offline: a scripted assistant, a temporary store, and no online evaluators.

The requests go straight into the app in this process (`httpx.ASGITransport`), so the
`assistant.override(...)` and `disable_evaluation()` context managers apply to them.
"""

from collections.abc import AsyncGenerator
from pathlib import Path

import httpx
import pytest
from pydantic_ai import models
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.conversation_store import SqliteConversationStore
from pydantic_evals.online import disable_evaluation

from tally.agents.assistant import assistant
from tally.web.app import create_app

REPLY = "Cara owes the most: she pays Alice £30."


@pytest.fixture
async def client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncGenerator[httpx.AsyncClient]:
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", False)  # a real model call would fail
    store = SqliteConversationStore(database=tmp_path / "conversations.sqlite")
    app = create_app(store=store, observability=False)
    transport = httpx.ASGITransport(app=app)
    with (
        # call_tools=[]: answer straight away instead of delegating with made-up arguments.
        assistant.override(model=TestModel(call_tools=[], custom_output_text=REPLY)),
        disable_evaluation(),  # the LLM judge would otherwise call a real model
    ):
        async with httpx.AsyncClient(transport=transport, base_url="http://tally.test") as c:
            yield c


async def test_the_chat_page_is_served(client: httpx.AsyncClient) -> None:
    response = await client.get("/")
    assert response.status_code == 200
    assert "<title>Tally</title>" in response.text


async def test_the_health_check_answers(client: httpx.AsyncClient) -> None:
    response = await client.get("/healthz")
    assert response.json() == {"status": "ok"}


async def test_a_chat_round_trip(client: httpx.AsyncClient) -> None:
    new = await client.post("/api/conversations")
    assert new.status_code == 201
    chat_id = new.json()["id"]
    assert (await client.get("/api/conversations")).json() == []  # nothing stored yet

    question = "Alice paid £60 for dinner for Alice, Bob and Cara. Who owes the most?"
    reply = await client.post(f"/api/conversations/{chat_id}/messages", json={"question": question})
    assert reply.status_code == 200
    assert reply.json() == {"reply": REPLY, "requests": 1}

    detail = (await client.get(f"/api/conversations/{chat_id}")).json()
    assert detail["turns"] == [
        {"role": "user", "text": question},
        {"role": "assistant", "text": REPLY},
    ]

    [summary] = (await client.get("/api/conversations")).json()
    assert summary["id"] == chat_id
    assert summary["title"] == "Alice paid £60 for dinner for Alice, Bob and Cara. Who owes…"
    assert summary["requests"] == 1


async def test_a_follow_up_continues_the_same_conversation(client: httpx.AsyncClient) -> None:
    for question in ["Alice paid £60 for dinner for Alice, Bob and Cara.", "Who owes the most?"]:
        response = await client.post("/api/conversations/ski/messages", json={"question": question})
        assert response.json()["requests"] == 1  # this turn only, not the running total

    detail = (await client.get("/api/conversations/ski")).json()
    assert [turn["role"] for turn in detail["turns"]] == ["user", "assistant"] * 2
    assert detail["title"] == "Alice paid £60 for dinner for Alice, Bob and Cara."  # the first


async def test_an_unknown_conversation_is_not_found(client: httpx.AsyncClient) -> None:
    assert (await client.get("/api/conversations/nope")).status_code == 404


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/api/conversations/ski/messages", {"question": ""}),
        ("/api/conversations/ski/messages", {}),
        ("/api/conversations/not%20allowed/messages", {"question": "hi"}),
    ],
    ids=["empty-question", "no-question", "bad-id"],
)
async def test_bad_requests_are_rejected(
    client: httpx.AsyncClient, path: str, body: dict[str, str]
) -> None:
    assert (await client.post(path, json=body)).status_code == 422
