"""Settler agent: the ledger -> `Settlement`, with the maths done as code in Monty.

Concepts to demonstrate:
- Harness `CodeMode`: the agent's tools are folded into a single `run_code` tool. The model
  writes one Python program that calls them as async functions (`await get_ledger()`), plus
  `import money` (our host module). It runs in a Monty sandbox with resource limits.
- `@agent.tool` with `RunContext[Deps]`: the docstring and signature become the function stub
  the model sees inside the sandbox.
- An output validator that independently re-checks the maths and raises `ModelRetry`.
"""

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import Caching
from pydantic_ai_harness import CodeMode
from pydantic_ai_harness.dbos import DBOSDurability

from tally.deps import TallyDeps
from tally.models import Ledger, Settlement
from tally.money import money_module
from tally.settings import get_settings

settler = Agent(
    get_settings().model,
    name="settler",
    description="Works out the fewest transfers that settle the current ledger.",
    deps_type=TallyDeps,
    output_type=Settlement,
    # TODO: instructions. Never do arithmetic in your head: use run_code. Get the data with
    # `await get_ledger()`, use `money.split_evenly` for shares, aim for the fewest transfers.
    instructions="TODO",
    capabilities=[
        Caching(),
        CodeMode(
            external_modules={"money": money_module},
            # Per snippet. Time spent awaiting tools doesn't count towards the duration.
            resource_limits={"max_duration_seconds": 10, "max_memory": 64 * 1024 * 1024},
            max_tool_calls=20,
        ),
        # Model requests become DBOS steps inside a workflow. `run_code` is not a step: on
        # recovery the sandbox re-runs, which is fine because the code is deterministic and
        # `get_ledger` only reads deps.
        DBOSDurability(),
    ],
    defer_model_check=True,
)


@settler.tool
async def get_ledger(ctx: RunContext[TallyDeps]) -> Ledger:
    """Return the ledger to settle: the people, the expenses, and who paid for what."""
    # NB: that docstring is what the model sees, so keep TODO notes in comments like this one.
    # TODO: return ctx.deps.ledger, or `raise ModelRetry(...)` if it's None ("extract first").
    #       Inside the sandbox this arrives as JSON: Decimal amounts become strings, so the
    #       model's code needs `Decimal(e["amount"])`. Say so in the instructions.
    raise NotImplementedError("TODO: settler get_ledger tool")


@settler.output_validator
async def check_balances(ctx: RunContext[TallyDeps], output: Settlement) -> Settlement:
    """Trust, but verify.

    TODO: compute each person's expected net balance from `ctx.deps.ledger` in plain Python
    (Decimal), compare with `output.net_balances()`, and `raise ModelRetry(...)` on mismatch.
    """
    raise NotImplementedError("TODO: settler output validator")
