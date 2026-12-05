"""Command line entry point.

    uv run tally doctor                       # check the wiring
    uv run tally settle "<message>"           # durable pipeline: extractor -> settler (DBOS)
    uv run tally settle --id trip "<msg>"     # ...with a workflow id you can resume or replay
    uv run tally settle --crash-after 8 "..." # ...and pull the plug 8s in, to try recovery
    uv run tally runs                         # recent workflows and their status
    uv run tally ask "<question>"             # assistant chat (SubAgents), stored per --chat
    uv run tally chats                        # stored conversations
    uv run tally serve                        # web chat on http://127.0.0.1:8000 (FastAPI)
    uv run tally eval                         # run the eval dataset

App modules are imported *inside* the commands, after `setup_observability()`, so that
Logfire's Pydantic instrumentation is active before any model classes are defined.
"""

import argparse
import asyncio
import os
import sys
import threading
import uuid

import logfire

from tally.observability import setup_observability
from tally.settings import get_settings


async def _doctor() -> None:
    from importlib.metadata import version

    from pydantic_monty import AsyncMonty

    settings = get_settings()
    print(f"model        : {settings.model}")
    print(f"judge model  : {settings.judge_model}")
    key_status = "set" if settings.anthropic_api_key else "MISSING (set ANTHROPIC_API_KEY)"
    print(f"api key      : {key_status}")

    async with AsyncMonty() as pool, pool.checkout() as session:
        result = await session.feed_run("sum(x * x for x in range(4))")
    print(f"monty        : ok (sum of squares 0..3 = {result})")
    print(f"harness      : pydantic-ai-harness {version('pydantic-ai-harness')}")
    print(f"dbos         : dbos {version('dbos')}")
    print(f"data dir     : {settings.data_dir.resolve()} (DBOS journal + conversations)")
    print("logfire      : configured (sends only if .logfire/ or LOGFIRE_TOKEN exists)")


def _crash_after(seconds: float) -> None:
    """Simulate a crash: kill the process mid-run with no cleanup (DBOS gets no say)."""

    def die() -> None:
        logfire.force_flush()  # keep the trace of what happened before the "crash"
        print(f"\n[crash] killed after {seconds}s. Rerun with the same --id.", file=sys.stderr)
        os._exit(1)

    timer = threading.Timer(seconds, die)
    timer.daemon = True
    timer.start()


async def _settle(message: str, workflow_id: str | None, crash_after: float | None) -> None:
    from dbos import SetWorkflowID

    from tally.durability import dbos_runtime
    from tally.models import NeedsClarification
    from tally.pipeline import settle_durably  # import before launch: registers the workflow

    workflow_id = workflow_id or f"settle-{uuid.uuid4().hex[:8]}"
    print(f"[workflow] {workflow_id}", file=sys.stderr)
    if crash_after is not None:
        _crash_after(crash_after)

    with dbos_runtime(), SetWorkflowID(workflow_id):
        result = await settle_durably(message)

    if isinstance(result, NeedsClarification):
        print("I need to know a bit more first:")
        for question in result.questions:
            print(f"  - {question}")
        # The question is this workflow's finished result, so rerunning the same id would only
        # replay it. A new run (no --id, or a new one) reads the message with your answers.
        print("\nAdd the answers to your message and run `tally settle` again (with a new --id).")
        return
    print(result.model_dump_json(indent=2))


async def _runs() -> None:
    from tally.durability import dbos_client, journal_path

    if not journal_path().exists():
        print("no workflows yet (run `tally settle` first)")
        return
    client = dbos_client()
    try:
        for run in await client.list_workflows_async(limit=10, sort_desc=True):
            print(f"{run.workflow_id:<24} {run.status:<10} {run.name}")
    finally:
        client.destroy()


async def _ask(question: str, conversation_id: str) -> None:
    from pydantic_ai import RunUsage

    from tally.chat import ask, open_store

    store = open_store()
    # A run that continues a conversation reports the conversation's running total as
    # `result.usage`, so this turn's share is the total minus what was there before.
    earlier = await store.load(conversation_id)
    before = earlier.usage if earlier is not None else RunUsage()

    result = await ask(store, question, conversation_id=conversation_id)
    print(result.output)
    print(f"\n[usage] this turn         : {result.usage - before}")
    print(f"[usage] whole conversation: {result.usage}")
    await _finish_online_evaluations()


async def _finish_online_evaluations() -> None:
    """Let background online evaluators finish before the process exits.

    `OnlineEvaluation` scores a run *after* it returns, as background tasks on this event
    loop. A long-running server never notices, but a CLI that exits straight away would kill
    them half-way, and their results would never reach Logfire.
    """
    from pydantic_evals.online import wait_for_evaluations

    await wait_for_evaluations()


async def _chats() -> None:
    from tally.chat import open_store

    for record in await open_store().list_conversations(limit=20):
        updated = f"{record.updated_at:%Y-%m-%d %H:%M}"
        requests = f"{record.usage.requests} requests"
        print(f"{record.conversation_id:<20} {updated}  {requests:<13} {record.title or ''}")


def _serve(host: str, port: int) -> None:
    import uvicorn

    from tally.web.app import create_app

    print(f"Tally chat on http://{host}:{port}  (Ctrl+C to stop)")
    uvicorn.run(create_app(), host=host, port=port, log_level="warning")


async def _eval() -> bool:
    from tally.evals.run import run_evals

    return await run_evals()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tally", description="Split group expenses.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="check the plumbing")

    settle = sub.add_parser("settle", help="settle up from a message (durable)")
    settle.add_argument("message")
    settle.add_argument("--id", dest="workflow_id", help="workflow id (rerun it to resume/replay)")
    settle.add_argument("--crash-after", type=float, metavar="SECONDS", help="simulate a crash")
    sub.add_parser("runs", help="list recent durable workflows")

    ask = sub.add_parser("ask", help="ask the assistant (conversation is stored)")
    ask.add_argument("question")
    ask.add_argument("--chat", default="default", help="conversation id (default: %(default)s)")
    sub.add_parser("chats", help="list stored conversations")

    serve = sub.add_parser("serve", help="web chat for the assistant (FastAPI)")
    serve.add_argument("--host", default="127.0.0.1", help="default: %(default)s")
    serve.add_argument("--port", type=int, default=8000, help="default: %(default)s")

    sub.add_parser("eval", help="run the eval dataset")
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()

    settings = get_settings()
    settings.export_provider_keys()
    setup_observability()

    match args.command:
        case "doctor":
            asyncio.run(_doctor())
        case "settle":
            asyncio.run(_settle(args.message, args.workflow_id, args.crash_after))
        case "runs":
            asyncio.run(_runs())
        case "ask":
            asyncio.run(_ask(args.question, args.chat))
        case "chats":
            asyncio.run(_chats())
        case "serve":
            _serve(args.host, args.port)
        case "eval":
            if not asyncio.run(_eval()):
                sys.exit(1)  # so a script or CI step sees the failure
        case _:
            parser.error(f"unknown command {args.command!r}")
