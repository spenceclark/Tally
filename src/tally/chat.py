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

from pydantic_ai import AgentRunResult
from pydantic_ai_harness.conversation_store import SqliteConversationStore

from tally.settings import get_settings


def open_store() -> SqliteConversationStore:
    """The conversation store: one SQLite file under the data dir (plumbing, done)."""
    data_dir = get_settings().data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    return SqliteConversationStore(database=data_dir / "conversations.sqlite")


async def ask(
    store: SqliteConversationStore, question: str, *, conversation_id: str
) -> AgentRunResult[str]:
    """Ask the assistant one question, continuing the stored conversation.

    TODO:
      1. `conversation = await store.load(conversation_id)`, or a new
         `Conversation(conversation_id=conversation_id)` if it's `None`
         (import `Conversation` from pydantic_ai).
      2. Rebuild the deps: `record = await store.read_record(conversation_id)`. If it has
         `record.metadata["ledger"]`, `TallyDeps(ledger=Ledger.model_validate(...))`,
         otherwise `TallyDeps()`.
      3. `result = await assistant.run(question, conversation=conversation, deps=deps)`
         (import `assistant` inside this function, like cli.py does).
      4. `await store.save(result.conversation)`. Save the *result's* conversation: it has the
         new messages, the updated usage, and the advanced revision.
      5. If `deps.ledger` is set, `await store.update(conversation_id, metadata={"ledger":
         deps.ledger.model_dump(mode="json")})`. `update` must come after `save`, because it
         raises for a conversation the store doesn't have yet.
      6. `return result`.

    Bonus: title new conversations with `store.update(..., title=..., expected_title=None)`
    (`expected_title=None` means "only if it has no title yet"), so `tally chats` reads well.
    """
    raise NotImplementedError("TODO: chat.ask")
