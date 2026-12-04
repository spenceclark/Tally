"""Multi-agent pattern 1 - programmatic hand-off, plus a durable version of it.

Your code decides the order: extractor -> settler. The model never chooses.
- `settle` is the plain function. The evals call it.
- `settle_durably` is the same thing as a DBOS workflow. `tally settle` calls it, so a run
  that dies halfway resumes instead of starting again (see tally/durability.py).
"""

import logfire
from dbos import DBOS
from pydantic_ai import RunUsage

from tally.agents.extractor import extractor
from tally.agents.settler import settler
from tally.deps import TallyDeps
from tally.models import NeedsClarification, Settlement


async def settle(message: str, *, usage: RunUsage | None = None) -> Settlement | NeedsClarification:
    """Turn a free-text expenses message into a `Settlement` or `NeedsClarification`."""

    deps = TallyDeps()
    with logfire.span("settle {message=}", message=message):
        extracted = await extractor.run(message, deps=deps, usage=usage)
        if isinstance(extracted.output, NeedsClarification):
            return extracted.output
        settled = await settler.run("Settle up.", deps=deps, usage=extracted.usage)
    return settled.output


@DBOS.workflow()
async def settle_durably(message: str) -> Settlement | NeedsClarification:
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
