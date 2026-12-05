"""Extractor agent: messy human text -> validated `Ledger`."""

import re
from collections.abc import Sequence
from decimal import Decimal

from pydantic_ai import Agent, ModelRetry, RunContext, UserContent
from pydantic_ai.capabilities import Caching
from pydantic_ai_harness.dbos import DBOSDurability

from tally.deps import TallyDeps
from tally.models import Ledger, NeedsClarification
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
- Record each amount exactly as written in the message ("£84" -> 84.00)
  or as quantity * unit price (below).
- "£20 each for three of us" -> one expense per person, never a computed total.
- The sender is usually one of the people named. Only add "Me" for the sender when they
  clearly paid or shared a cost and their name never appears in the message.
- If the message gives a head count ("all four of us"), `people` must have exactly that
  many names.
- Counts are head counts too: "6 shots, we all had one each" means 6 people, like "all four of us".
- Quantity * unit price ("50 litres at £1.92") → record the product (96.00),
  and show the working in the description ("50 litres * £1.92").
- Every purchase needs its own price from the message. Never reuse an earlier price for a different
  purchase ("4 more lagers" doesn't mean they were £4.20 too). If a purchase has no price, ask.
- The exception is when the message itself says the price is the same: "same again",
  "another round at the same price", "£4.20 each all night". Then it's stated, not guessed.
- If people had different amounts of a shared cost, give `shares`.
  For example, 2 shots versus 1 is 2 and 1.
- A journey: each leg's cost is shared by whoever was on that leg. Petrol there and back,
  where two people only came back, gives 3 shares to each person on both legs and 1 to
  each person on the way back only.
- Leave shares out for an even split.

If something is unclear:
- Ask only when a missing piece changes the numbers and there's no reasonable guess: no amount
  or price at all, or nobody you could reasonably say paid.
- Ask about every gap at once, not one per turn.
- Otherwise choose the most likely reading and add it to assumptions: one plain sentence per guess,
  e.g. "Parking split between Dave and Cara only, since they drove."
- That includes who paid, who shared a cost, and how you read an amount. If you didn't guess
  anything, leave it empty.
- Only list real guesses: something you had to decide because the message didn't say.
  Don't list what the message states, like a £ sign, a name, or who's left out.
  Most messages need none, or one or two.
- Any expense not split between everyone: unless the message says exactly who shared it,
  that's a guess. List it.
- Any expense with shares is a guess, unless the message gives the portions
  ("Hattie and Eve had 2 each"). List it, with the reason,
  e.g. "Petrol split by leg: Alice and Bob only came back in the car."
"""

extractor = Agent(
    get_settings().model,
    name="extractor",
    description="Turns a free-text description of shared spending into a structured ledger, "
    "or the questions it needs answered first.",
    deps_type=TallyDeps,
    output_type=[Ledger, NeedsClarification],
    instructions=INSTRUCTIONS,
    capabilities=[Caching(), DBOSDurability()],
    defer_model_check=True,
    retries={"output": 3},
)


@extractor.output_validator
async def check_grounded(
    ctx: RunContext[TallyDeps], output: Ledger | NeedsClarification
) -> Ledger | NeedsClarification:
    """Reject hallucinated data, then remember the good ledger.

    If the output is `NeedsClarification`, skip the grounding check and just return it.
    """

    if isinstance(output, NeedsClarification):
        ctx.deps.ledger = None
        return output

    allowed = allowed_amounts(prompt_text(ctx.prompt))

    for expense in output.expenses:
        if expense.amount not in allowed:
            raise ModelRetry(
                f"{expense.amount} isn't in the message. Record each amount as written, or as "
                "quantity * unit price; never add separate amounts together."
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


def allowed_amounts(text: str) -> set[Decimal]:
    """Amounts written in the text, plus quantity * price ('50 litres at £1.92' -> 96.00)."""
    numbers = amounts_in(text)
    products = {(a * b).quantize(Decimal("0.01")) for a in numbers for b in numbers}
    return numbers | products
