# Tally

Paste a messy message about shared spending and get back exactly who pays whom.

> "Dinner was £84, Alice paid, split between all four of us. Bob got the taxi home for him
> and Cara, £18. Dan bought the wine, £30, but Cara doesn't drink."

```text
Cara -> Alice  £30.00
Bob  -> Alice  £22.00
Dan  -> Alice  £ 1.00
```

(Alice paid £84 and her share is £31, so she's +£53. Bob is −£22, Cara −£30, Dan −£1.)

## What it handles

- **Asks instead of guessing.** If an amount or a price is missing, the extractor returns
  `NeedsClarification` instead of a ledger, and the assistant puts the questions to you. Your
  answer is added to the original message and read again.
- **Lists every guess.** Anything it had to decide goes in `Ledger.assumptions` ("Parking split
  between Dave and Cara only, since they drove"), and the assistant reads them back so you can
  correct them.
- **Quantity × price.** "50 litres at £1.92" is recorded as £96.00. The grounding check accepts
  amounts written in the message, or the product of two of its numbers, and nothing else.
- **No borrowed prices.** "4 more lagers" with no price is a question, not £4.20 again, unless
  the message says so ("same again").
- **Uneven splits.** An expense can carry weighted `shares`: "Hattie and Eve had 2 each", or
  petrol split by journey leg when two people only came back in the car.

It's a small, clear problem where each part of the Pydantic stack has a real job:

| Part | File | What it demonstrates |
| --- | --- | --- |
| **Pydantic** | `src/tally/models.py` | `Decimal` money, constrained types, field/model validators, computed fields, and schema descriptions the LLM reads |
| **pydantic-settings** | `src/tally/settings.py` | typed config from env / `.env`, `SecretStr` |
| **Pydantic AI** | `src/tally/agents/extractor.py` | structured output with two possible types (`Ledger` or `NeedsClarification`), deps, `@output_validator` + `ModelRetry` |
| **Monty** | `src/tally/money.py` | an `ExternalModule` (host functions + `.pyi` stubs) that sandboxed code can `import money`: `split_evenly` and `split_by_shares`, exact to the penny |
| **Harness: CodeMode** | `src/tally/agents/settler.py` | the model writes one Python program that calls `get_ledger()` and `money`; CodeMode runs it in Monty with resource limits, and a validator re-checks the maths |
| **Harness: SubAgents** | `src/tally/agents/assistant.py` | delegation: one `delegate_task` tool over a roster of agents, with deps and usage forwarded |
| **Multi-agent (core)** | `src/tally/pipeline.py` | programmatic hand-off: code runs extractor then settler, with shared deps and `usage` |
| **Pydantic Evals** | `src/tally/evals/dataset.py` | `Dataset`/`Case`, a custom deterministic evaluator, `LLMJudge`, `HasMatchingSpan` (trace-based) and `IsInstance` (for cases where the right answer is a question). `tally eval` ends with PASSED or FAILED and exits with an error code on failure |
| **Online evaluation** | `src/tally/evals/online.py` | the `Brief` evaluator and an `LLMJudge`, attached to the assistant with `OnlineEvaluation`, score every live reply in the background. Results show up in Logfire |
| **ConversationStore** | `src/tally/chat.py` | `tally ask` is a chat that survives the process: `Conversation` + `SqliteConversationStore` load/save by id, with the ledger kept in the record's `metadata` |
| **Durability (DBOS)** | `src/tally/pipeline.py`, `src/tally/durability.py` | `tally settle` as a `@DBOS.workflow`. `DBOSDurability()` on the agents journals each model call, so a crashed run resumes where it stopped |
| **Logfire** | `src/tally/observability.py` | `instrument_pydantic_ai`, `instrument_pydantic`, `instrument_monty`, `instrument_fastapi`, plus a custom `settle` span in `pipeline.py` |
| **Web chat (FastAPI)** | `src/tally/web/` | `tally serve`: a small JSON API over `chat.ask` plus a one-page chat UI. It shares the conversation store with `tally ask` |

```text
message ──► extractor ─┬─► Ledger (stored on TallyDeps) ──► settler ──► Settlement
                       │                                    │   ▲  (validator re-checks)
                       └─► or questions                     ▼   │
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

Instead of the wizard, you can put a Logfire write token in `.env` as `LOGFIRE_TOKEN`.
Without Logfire credentials, everything still runs; traces just aren't sent anywhere.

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

```text
GET  /healthz                           liveness check (used by the Docker HEALTHCHECK)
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
uv run tally ask --chat ski "Who owes the most?"
uv run tally chats
uv run tally serve                      # web chat on http://127.0.0.1:8000
uv run tally eval
```

## Docker

The image holds everything `tally serve` needs: the agents, the API, the chat page and all
dependencies from `uv.lock` (Monty's sandbox runtime, DBOS, Logfire). Keys are passed at run
time, never built in.

```powershell
docker run -p 8000:8000 --env-file .env -v tally-data:/data ghcr.io/spenceclark/tally:latest
```

Then open <http://localhost:8000>. `/data` holds the conversation store and the DBOS journal, so
the volume keeps chats across restarts. `--env-file .env` passes your keys in; on a machine
without a `.env`, use `-e ANTHROPIC_API_KEY=... -e LOGFIRE_TOKEN=...` instead.

To run your own changes, build locally and run that instead:

```powershell
docker build -t tally .
docker run -p 8000:8000 --env-file .env -v tally-data:/data tally
```

`.github/workflows/docker.yml` builds it on GitHub: every pull request gets a build and a smoke
test (`tally doctor` runs Monty, then `/healthz`, the chat page and the API are checked).
Pushes to `main` and `v*` tags also publish an amd64 + arm64 image to
`ghcr.io/spenceclark/tally`, tagged `latest`, `main` and `sha-<commit>` (plus the version for
a `v*` tag).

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
- `Expense.shares` is a list of `{person, weight}`, not a `dict`: Claude's structured output
  can't fill in `dict` fields (strict mode turns them into an object with no properties, so they
  always come back `{}`).

## Known limitations

- **No households.** A couple is settled as two people, so you can get a payment between them.
- **No repayments.** "Dan already paid Alice back" isn't something the ledger can record yet.
- **Odd pennies** go to whoever comes first in `split_between`, so two runs can differ by 1p.
- **Grounding** proves every amount came from the message, but not from the right part of it.
- **Assumptions can be noisy:** it sometimes lists things the message states outright.
