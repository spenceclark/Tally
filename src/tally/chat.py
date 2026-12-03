"""Conversations that outlive the process, with a `ConversationStore`.

`tally ask` is a chat: ask "who owes the most?" today and "what if Dan already paid?"
tomorrow, and the assistant should remember. pydantic-ai models that with two pieces:

- `Conversation` (pydantic_ai): everything a chat carries between runs. That's the messages,
  the running `usage`, its `conversation_id`, and any deferred tool calls it's waiting on.
  Every run returns one as `result.conversation`, and `agent.run(..., conversation=...)`
  takes it back.
- `ConversationStore` (pydantic_ai): load and save a `Conversation` by id. It stores each
  message once, appends only new ones, and refuses a save if someone else saved in between
  (`ConversationConflict`). `SqliteConversationStore` (pydantic-ai-harness) is the SQLite
  backend.

What a conversation does NOT carry is your `deps`. The ledger the extractor built lives on
`TallyDeps`, and a fresh `TallyDeps()` each turn would forget it. So keep it beside the
conversation in the record's `metadata` (set with `store.update`). The `Ledger` model
round-trips through `model_dump(mode="json")` / `Ledger.model_validate(...)`.
"""

from pydantic_ai import AgentRunResult, Conversation
from pydantic_ai_harness.conversation_store import SqliteConversationStore

from tally.agents.assistant import assistant
from tally.deps import TallyDeps
from tally.models import Ledger
from tally.settings import get_settings


def open_store() -> SqliteConversationStore:
    """The conversation store: one SQLite file under the data dir (plumbing, done)."""
    data_dir = get_settings().data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    return SqliteConversationStore(database=data_dir / "conversations.sqlite")


async def ask(
    store: SqliteConversationStore, question: str, *, conversation_id: str
) -> AgentRunResult[str]:
    """Ask the assistant one question, continuing the stored conversation."""

    # Load the conversation from the store, or create a new one if it doesn't exist.
    conversation = await store.load(conversation_id)
    if conversation is None:
        conversation = Conversation(conversation_id=conversation_id)

    # Read the record from the store to get the ledger from metadata, if it exists.
    record = await store.read_record(conversation_id)
    if record is not None and record.metadata and "ledger" in record.metadata:
        deps = TallyDeps(ledger=Ledger.model_validate(record.metadata["ledger"]))
    else:
        deps = TallyDeps()

    # Call the assistant agent
    result = await assistant.run(question, conversation=conversation, deps=deps)

    # Save the updated conversation and ledger back to the store.
    await store.save(result.conversation)
    if deps.ledger is not None:
        await store.update(
            conversation_id, metadata={"ledger": deps.ledger.model_dump(mode="json")}
        )

    return result
