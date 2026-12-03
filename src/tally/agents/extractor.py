"""Extractor agent: messy human text -> validated `Ledger`."""

import re
from collections.abc import Sequence
from decimal import Decimal

from pydantic_ai import Agent, ModelRetry, RunContext, UserContent
from pydantic_ai.capabilities import Caching
from pydantic_ai_harness.dbos import DBOSDurability

from tally.deps import TallyDeps
from tally.models import Ledger
from tally.settings import get_settings

INSTRUCTIONS = """\
You turn a message about shared spending into a ledger.

People:
- Include everyone mentioned, even people who never paid.
- "Me" / "I" is the sender. If the sender isn't named, use "Me" for them.

Amounts:
- If no currency is given, assume GBP as the currency.
- If amounts are in different currencies, use the most common one and mention it in an
  expense description. Do not attempt to convert currencies yourself; just note the discrepancy.
- Record each amount exactly as written in the message ("£84" -> 84.00).
- "£20 each for three of us" -> one expense per person, never a computed total.
- The sender is usually one of the people named. Only add "Me" for the sender when they
  clearly paid or shared a cost and their name never appears in the message.
- If the message gives a head count ("all four of us"), `people` must have exactly that
  many names.

If something is unclear, choose the most likely reading and mention it in an expense description.
"""

extractor = Agent(
    get_settings().model,
    name="extractor",
    description="Turns a free-text description of shared spending into a structured ledger.",
    deps_type=TallyDeps,
    output_type=Ledger,
    instructions=INSTRUCTIONS,
    capabilities=[Caching(), DBOSDurability()],
    defer_model_check=True,
)


@extractor.output_validator
async def check_grounded(ctx: RunContext[TallyDeps], output: Ledger) -> Ledger:
    """Reject hallucinated data, then remember the good ledger."""

    amounts_in_message = amounts_in(prompt_text(ctx.prompt))

    for expense in output.expenses:
        if expense.amount not in amounts_in_message:
            raise ModelRetry(
                f"{expense.amount} doesn't appear in the message. "
                "Record each amount exactly as written; never add amounts up."
            )
    ctx.deps.ledger = output
    return output


def prompt_text(prompt: str | Sequence[UserContent] | None) -> str:
    """The text of a run's prompt: images and other non-text parts are ignored."""
    if prompt is None:
        return ""
    if isinstance(prompt, str):
        return prompt
    return " ".join(part for part in prompt if isinstance(part, str))


def amounts_in(text: str) -> set[Decimal]:
    """Every number in the text, e.g. 'Dinner was £84, taxi £12.5' -> {84, 12.5}."""

    numbers = re.findall(r"\d[\d,]*(?:\.\d+)?", text)
    return {Decimal(n.replace(",", "")) for n in numbers}
