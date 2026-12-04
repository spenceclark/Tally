# Tally

Paste a messy message about shared spending and get back exactly who pays whom.

> "Dinner was £84, Alice paid, split between all four of us. Bob got the taxi home for him
> and Cara, £18. Dan bought the wine, £30, but Cara doesn't drink."

```
Cara -> Alice  £30.00
Bob  -> Alice  £22.00
Dan  -> Alice  £ 1.00
```

(Alice paid £84 and her share is £31, so she's +£53. Bob is −£22, Cara −£30, Dan −£1.
That's also a good first eval case.)

It's a small, clear problem where each part of the Pydantic stack has a real job:

| Part | File | What it demonstrates |
|---|---|---|
| **Pydantic** | `src/tally/models.py` | `Decimal` money, constrained types, field/model validators, computed fields, and schema descriptions the LLM reads |
| **pydantic-settings** | `src/tally/settings.py` *(done)* | typed config from env / `.env`, `SecretStr` |
| **Pydantic AI** | `src/tally/agents/extractor.py` | structured output, deps, `@output_validator` + `ModelRetry` |
| **Monty** | `src/tally/money.py` | an `ExternalModule` (host functions + `.pyi` stubs) that sandboxed code can `import money` |
| **Harness: CodeMode** | `src/tally/agents/settler.py` | the model writes one Python program that calls `get_ledger()` and `money`; CodeMode runs it in Monty with resource limits, and a validator re-checks the maths |
| **Harness: SubAgents** | `src/tally/agents/assistant.py` | delegation: one `delegate_task` tool over a roster of agents, with deps and usage forwarded |
| **Multi-agent (core)** | `src/tally/pipeline.py` | programmatic hand-off: your code runs extractor then settler, with shared deps and `usage` |
| **Pydantic Evals** | `src/tally/evals/dataset.py` | `Dataset`/`Case`, a custom deterministic evaluator, `LLMJudge`, and `HasMatchingSpan` (trace-based) |
| **Online evaluation** | `src/tally/evals/online.py` | the `Brief` evaluator and an `LLMJudge`, attached to the assistant with `OnlineEvaluation`, score every live reply in the background. Results show up in Logfire |
| **ConversationStore** | `src/tally/chat.py` | `tally ask` is a chat that survives the process: `Conversation` + `SqliteConversationStore` load/save by id, with the ledger kept in the record's `metadata` |
| **Durability (DBOS)** | `src/tally/pipeline.py`, `src/tally/durability.py` *(config done)* | `tally settle` as a `@DBOS.workflow`. `DBOSDurability()` on the agents journals each model call, so a crashed run resumes where it stopped |
| **Logfire** | `src/tally/observability.py` *(done)* | `instrument_pydantic_ai`, `instrument_pydantic`, `instrument_monty`, `instrument_fastapi`; custom spans are up to you |
| **Web chat (FastAPI)** | `src/tally/web/` *(done)* | `tally serve`: a small JSON API over `chat.ask` plus a one-page chat UI. It shares the conversation store with `tally ask` |

```
message ──► extractor ──► Ledger (stored on TallyDeps) ──► settler ──► Settlement
            (structured output,                            │   ▲  (validator re-checks)
             grounding validator)                          ▼   │
                                   CodeMode run_code ──► Monty: get_ledger(), import money
assistant ──(SubAgents: delegate_task)──► extractor, then settler        all ──► Logfire
evals ──► pipeline × N cases ──► NetBalancesMatch / LLMJudge / HasMatchingSpan(run_code)

tally settle ──► settle_durably (DBOS workflow) ──► settle      journal: .tally/dbos.sqlite
tally ask    ──► load Conversation ─► assistant ─► save        store:   .tally/conversations.sqlite
tally serve  ──► FastAPI ─► same ask() as above                 (same store)
```

**Two kinds of persistence:**
- **ConversationStore** keeps state *between* runs: a chat you come back to tomorrow.
- **DBOS** keeps state *within* one run: a pipeline that dies halfway picks up from its last
  finished model call instead of paying for all of them again.

They're different tools for different jobs, so each command uses one. The harness also has
`StepPersistence`, which sits between the two: it snapshots a run without an engine. It isn't
used here.

`pydantic-ai-harness` is its own package (0.77, released in lockstep with `pydantic-ai` 2.77
and pinned to it). Neither `pydantic-ai` nor `pydantic-ai-slim` installs it, so it's listed
separately in `pyproject.toml` with the `code-mode` and `dbos` extras.
`DBOSDurability` is imported from `pydantic_ai_harness.dbos`, its long-term home (the same
object as `pydantic_ai.durable_exec.dbos`).

## Setup

```powershell
uv sync
copy .env.example .env      # then add ANTHROPIC_API_KEY
uvx logfire-cli wizard --task pydantic-ai   # optional: sends traces to your Logfire project
uv run tally doctor
```

Without Logfire credentials, everything still runs; traces just aren't sent anywhere.

## What's done vs. what you build

**Done (plumbing):** project config (ruff, strict pyright, pytest), settings, Logfire
bootstrap, agent construction and typing (including the CodeMode, SubAgents and
DBOSDurability config), the DBOS runtime and conversation-store setup, the CLI, the eval runner,
and smoke tests that prove every library works on this machine.

**Yours:** every `raise NotImplementedError("TODO: ...")`. Each one has a docstring naming
the concept and the exact API to use. Suggested order:

1. `models.py`: the domain model. Write `tests/test_models.py` as you go (no LLM needed).
2. `money.py` `split_evenly`: pure Python, so write `tests/test_money.py` first.
3. `agents/extractor.py`: instructions + grounding validator. Try it with `TestModel`, then for real.
4. `agents/settler.py`: instructions, `get_ledger` tool, and the balance-checking validator.
5. `pipeline.py` `settle`, then `uv run tally settle "..."`. Look at the trace in Logfire: you
   should see `execute_tool run_code` with the Monty `session` / `run code` spans nested
   inside `invoke_agent settler`.
6. Read `pipeline.py` `settle_durably` (done, one line) and try a crash (see below).
7. `evals/dataset.py`: cases + `NetBalancesMatch`, then `uv run tally eval`.
8. `agents/assistant.py` instructions and `chat.py` `ask`. Then `uv run tally ask "..."`,
   ask a follow-up, and check `uv run tally chats`.
9. `evals/online.py`: evaluators that score live replies. Ask something, then look at
   Live monitoring in Logfire.
10. `uv run tally serve` and chat in the browser (plumbing, done; see below).

`tests/test_plumbing.py` and `tests/test_persistence.py` have offline examples of driving `CodeMode` and `SubAgents` with a
scripted `FunctionModel`, plus a conversation-store round trip and a DBOS workflow that runs
once per id. Copy those patterns for your own tests.

### Trying durability

```powershell
uv run tally settle --id trip-1 --crash-after 8 "Dinner was £84, Alice paid..."
uv run tally runs        # trip-1 is PENDING
uv run tally settle --id trip-1 "Dinner was £84, Alice paid..."
```

The second run finishes the job without calling the model for the extractor again. In
Logfire the resumed run still has a `chat` span for the extractor, but it's served from the
DBOS journal and nothing goes to Anthropic. (You may see a DBOS warning that the workflow "already
exists in queue". That's launch-time recovery and your rerun meeting, and it's harmless.)
Run `--id trip-1` once more and you get the stored result straight away, with no model calls.

Two things to know while developing:
- A workflow that **failed** is finished too. Rerunning its id replays the stored error
  without running your fixed code, so use a new id (or none: the default is a fresh one).
- Every `tally settle` launches DBOS, and launching resumes *any* unfinished workflow, not
  just the id you passed. A crash demo you never finished will complete (with model calls) on
  your next `settle`. `tally runs` shows what's pending.
- `durability.py` pins `application_version`, so you can edit code between a crash and the
  rerun. By default DBOS only recovers runs recorded by identical workflow code.

### The web chat

```powershell
uv run tally serve                # then open http://127.0.0.1:8000
uv run tally serve --port 8765
```

The sidebar lists stored conversations, newest first. Click one to carry on asking in it,
or press **+ New chat**. A new chat takes its first question as its title. Each reply shows
how many model requests that turn took (sub-agents included) and how long it took.

The web chat and `tally ask` use the same store, so a chat started in either shows up in both.
The API behind the page:

```
GET  /api/conversations                 stored conversations, most recent first
POST /api/conversations                 a fresh id (stored on its first message)
GET  /api/conversations/{id}            its messages, as user/assistant turns
POST /api/conversations/{id}/messages   {"question": "..."} -> {"reply": "...", "requests": N}
```

FastAPI also serves interactive API docs at `/docs`. `tests/test_web.py` drives the API
offline with a scripted `TestModel`.

## Commands

```powershell
uv run tally doctor
uv run tally settle "Alice paid £60 for dinner for Alice, Bob and Cara"
uv run tally settle --id trip-1 "..."   # durable: resume or replay by id
uv run tally runs
uv run tally ask --chat ski "We did a weekend away... who owes what?"
uv run tally ask --chat ski "What if Dan already paid Alice back?"
uv run tally chats
uv run tally serve                      # web chat on http://127.0.0.1:8000
uv run tally eval
```

## Quality gate (all must be clean)

```powershell
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest
```

Pyright runs in `strict` mode from `[tool.pyright]` in `pyproject.toml`; Pylance reads the
same section, so the editor and the CLI agree.

## Notes

- Agents use `defer_model_check=True`, so they can be built at import time without an API
  key (otherwise pydantic-ai raises as soon as `Agent("anthropic:...")` is constructed).
- `logfire.instrument_pydantic()` only affects models defined *after* it runs, which is why
  `cli.py` imports app modules inside each command.
- All local state lives in `.tally/` (gitignored; `TALLY_DATA_DIR` moves it). Delete it to
  start fresh.
- Change model with `TALLY_MODEL=openai:...`. You'd also need the `openai` extra on
  `pydantic-ai-slim`.
