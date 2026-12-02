"""Multi-agent pattern 1 - programmatic hand-off, plus a durable version of it.

Your code decides the order: extractor -> settler. The model never chooses.
- `settle` is the plain function. The evals call it.
- `settle_durably` is the same thing as a DBOS workflow. `tally settle` calls it, so a run
  that dies halfway resumes instead of starting again (see tally/durability.py).
"""

from dbos import DBOS
from pydantic_ai import RunUsage

from tally.models import Settlement


async def settle(message: str, *, usage: RunUsage | None = None) -> Settlement:
    """Turn a free-text expenses message into a `Settlement`.

    TODO:
      1. `deps = TallyDeps()` (one object shared by both runs: tally/deps.py)
      2. `extracted = await extractor.run(message, deps=deps, usage=usage)`
         (its output validator stores the ledger on `deps`)
      3. `settled = await settler.run("Settle up.", deps=deps, usage=extracted.usage)`
         Passing `usage` along adds up tokens/cost across both agents.
      4. return `settled.output`
    Logfire: wrap it in `with logfire.span("settle {message=}", message=message):` so both
    agent runs (and the Monty sessions inside them) nest under one parent span.
    """
    raise NotImplementedError("TODO: pipeline.settle")


@DBOS.workflow()
async def settle_durably(message: str) -> Settlement:
    """`settle`, as a DBOS workflow (the body is done; the understanding is yours).

    Make sure you can explain why this one line is enough:
      - The model calls inside are DBOS steps, because both agents carry `DBOSDurability()`.
        On recovery DBOS re-runs this function, and finished steps return their stored output.
      - `deps` is created *inside* the workflow (in `settle`), so replay rebuilds it. When the
        extractor's model step replays, its output validator runs again and refills
        `deps.ledger` before the settler needs it.
      - The arguments and return value are journaled too, so keep them plain data
        (a `str` in, a Pydantic model out). Don't pass `deps` or a `RunUsage` in.
      - Calling it again with the same workflow id (`SetWorkflowID`) doesn't run it again.
        You get the stored result.
    """
    return await settle(message)
