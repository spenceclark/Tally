"""Settler agent: the ledger -> `Settlement`, with the maths done as code in Monty."""

from decimal import Decimal

from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.capabilities import Caching
from pydantic_ai_harness import CodeMode
from pydantic_ai_harness.dbos import DBOSDurability

from tally.deps import TallyDeps
from tally.models import Ledger, Settlement
from tally.money import money_module
from tally.settings import get_settings

INSTRUCTIONS = """\
You settle a shared-expenses ledger: work out who pays whom so everyone ends up even.

How to work:
- Never do arithmetic in your head. Do all the maths in one run_code program.
- In that program: `import money` and `from decimal import Decimal`.
- Get the data with `await get_ledger()`. Amounts arrive as strings: use Decimal(e["amount"]).
- Each person's balance = what they paid - their share of each expense they're in.
  Your answer is checked against exactly this rule, to the penny.
- Shares: if the expense has shares, by_person = {s["person"]: s["weight"] for s in e["shares"]}
  and weights = [by_person[name] for name in split_between]; otherwise 1 for everyone.
  Then money.split_by_shares(amount, weights), assigned in split_between order.
- Then pay off debts with as few transfers as possible: repeatedly have the person who owes
  the most pay the person owed the most.

Your answer:
- Copy every amount exactly from your program's output; never retype or round it.
- Each transfer is a positive amount, in pounds and pence, between two different people.
- If everyone is already even, return no transfers.
- explanation: one or two plain sentences a non-technical person can follow.
"""

settler = Agent(
    get_settings().model,
    name="settler",
    description="Works out the fewest transfers that settle the current ledger.",
    deps_type=TallyDeps,
    output_type=Settlement,
    instructions=INSTRUCTIONS,
    capabilities=[
        Caching(),
        CodeMode(
            external_modules={"money": money_module},
            # Per snippet. Time spent awaiting tools doesn't count towards the duration.
            resource_limits={"max_duration_seconds": 10, "max_memory": 64 * 1024 * 1024},
            max_tool_calls=20,
        ),
        DBOSDurability(),
    ],
    defer_model_check=True,
)


@settler.tool
async def get_ledger(ctx: RunContext[TallyDeps]) -> Ledger:
    """Return the ledger to settle: the people, the expenses, and who paid for what."""
    ledger = ctx.deps.ledger
    if ledger is None:
        raise RuntimeError("settler ran without a ledger: run the extractor first")
    return ledger


@settler.output_validator
async def check_balances(ctx: RunContext[TallyDeps], output: Settlement) -> Settlement:
    """Reject a settlement whose transfers don't produce the ledger's net balances"""

    ledger = ctx.deps.ledger
    if ledger is None:
        raise RuntimeError("settler ran without a ledger: run the extractor first")

    expected = ledger.net_balances()
    actual = output.net_balances()
    if actual != expected:
        wrong = [
            f"{name} should be {expected.get(name, Decimal(0))} "
            f"but your transfers give {actual.get(name, Decimal(0))}"
            for name in sorted(expected.keys() | actual.keys())
            if expected.get(name, Decimal(0)) != actual.get(name, Decimal(0))
        ]
        raise ModelRetry("Balances don't match the ledger: " + "; ".join(wrong))
    return output
