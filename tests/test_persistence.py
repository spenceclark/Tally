"""Smoke tests for the two kinds of persistence. No API key or network needed.

- ConversationStore: state *between* runs (a chat you come back to).
- DBOS durability:   state *within* a run (a workflow that resumes, or replays, by id).
"""

from collections.abc import AsyncGenerator
from pathlib import Path

import pytest
from dbos import DBOS, SetWorkflowID
from pydantic import BaseModel
from pydantic_ai import Agent, Conversation, ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.conversation_store import SqliteConversationStore
from pydantic_ai_harness.dbos import DBOSDurability

from tally.durability import dbos_runtime


class Note(BaseModel):
    text: str


async def test_conversation_store_carries_a_chat(tmp_path: Path) -> None:
    store = SqliteConversationStore(database=tmp_path / "conversations.sqlite")
    agent = Agent(TestModel(custom_output_text="ok"), name="chatty")

    for prompt in ["first question", "follow-up"]:
        conversation = await store.load("chat-1") or Conversation(conversation_id="chat-1")
        result = await agent.run(prompt, conversation=conversation)
        await store.save(result.conversation)

    loaded = await store.load("chat-1")
    assert loaded is not None
    assert len(loaded.messages) == 4  # two requests, two responses
    assert loaded.usage.requests == 2  # usage accumulates across the turns

    # What the messages can't hold (our deps) goes in the record's metadata, as JSON.
    await store.update("chat-1", metadata={"note": Note(text="hi").model_dump(mode="json")})
    record = await store.read_record("chat-1")
    assert record is not None
    assert record.metadata is not None
    assert Note.model_validate(record.metadata["note"]) == Note(text="hi")


# ---------------------------------------------------------------- DBOS

model_calls: list[str] = []


def _counting_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    model_calls.append("called")
    return ModelResponse(parts=[TextPart(f"answer #{len(model_calls)}")])


# Agents and workflows are defined at import time, before DBOS launches (as in tally itself).
durable_agent = Agent(
    FunctionModel(_counting_model), name="durable_agent", capabilities=[DBOSDurability()]
)


@DBOS.workflow()
async def answer_durably(question: str) -> Note:
    result = await durable_agent.run(question)
    return Note(text=result.output)


@pytest.fixture
async def dbos_launched(tmp_path: Path) -> AsyncGenerator[None]:
    with dbos_runtime(tmp_path):
        yield


@pytest.mark.usefixtures("dbos_launched")
async def test_dbos_workflow_runs_once_per_id() -> None:
    model_calls.clear()
    with SetWorkflowID("trip-1"):
        first = await answer_durably("who owes what?")
    with SetWorkflowID("trip-1"):
        again = await answer_durably("who owes what?")

    assert first == again == Note(text="answer #1")
    assert model_calls == ["called"]  # the second call was answered from the journal

    steps = await DBOS.list_workflow_steps_async("trip-1")
    assert [s["function_name"] for s in steps] == ["durable_agent__model.request"]
