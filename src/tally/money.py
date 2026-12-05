"""Monty: a host module that model-written code can `import money`.

How Monty is used in Tally:
- The settler agent has the harness's `CodeMode` capability. Instead of calling tools one at a
  time, the model writes one Python program, and CodeMode runs it inside a Monty sandbox: a
  separate worker process with no filesystem or network access and with time/memory limits.
- Monty can't import third-party code, but you can hand it an `ExternalModule`. The sandbox
  sees an ordinary module; each call actually runs *your* function on the host. Its `.pyi`
  stubs are shown to the model, and Monty type-checks calls against them.

Why it's here: LLMs are bad at arithmetic, and splitting money has a classic trap (£10 / 3
can't be three equal amounts in pennies). So the fiddly, must-be-exact rule lives in tested
host code, and the model just composes it.
"""

from decimal import Decimal

from pydantic_monty import ExternalModule


def split_evenly(total: Decimal, ways: int) -> list[Decimal]:
    """Split `total` into `ways` amounts (to the penny) that add up *exactly* to `total`.

    Extra pennies are distributed starting from the first element.
    Totals must be non-negative and specified to whole pennies.
    Ways must be positive.
    """

    if ways <= 0:
        raise ValueError("Cannot split by zero or negative ways")

    if total < 0:
        raise ValueError("Cannot split a negative total")

    if total != total.quantize(Decimal("0.01")):
        raise ValueError(f"total must be whole pennies, got {total}")

    pennies = int(total * 100)  # e.g 20 = 2000 pennies
    base, leftover = divmod(pennies, ways)  # divide with modulus to get integer and remainder
    result = [Decimal(base) / 100] * ways  # start with the base amount for each way
    for i in range(leftover):  # for each left over penny, add until all leftovers are distributed
        result[i] += Decimal("0.01")
    return result


def split_by_shares(total: Decimal, shares: list[int]) -> list[Decimal]:
    """Split `total` in proportion to `shares`, to the penny, adding up exactly to `total`."""
    if not shares or any(s <= 0 for s in shares):
        raise ValueError("Shares must be a non-empty list of positive integers")

    if total < 0:
        raise ValueError("Cannot split a negative total")

    if total != total.quantize(Decimal("0.01")):
        raise ValueError(f"total must be whole pennies, got {total}")

    pennies = int(total * 100)
    total_shares = sum(shares)
    result = [Decimal(pennies * s // total_shares) / 100 for s in shares]
    leftover = pennies - sum(int(r * 100) for r in result)
    for i in range(leftover):
        result[i] += Decimal("0.01")
    return result


# The stubs are what the model sees (in the run_code tool description) and what Monty
# type-checks against. Keep them in sync with the functions above.
STUBS = '''\
from decimal import Decimal

def split_evenly(total: Decimal, ways: int) -> list[Decimal]:
    """Split total into `ways` penny amounts that sum exactly to total.

    Extra pennies go to the first amounts. total must be >= 0 and in whole pennies
    (round it first); ways must be >= 1. Raises ValueError otherwise.
    """

def split_by_shares(total: Decimal, shares: list[int]) -> list[Decimal]:
    """Split total in proportion to `shares`, to the penny, adding up exactly to `total`.

    Shares must be a non-empty list of positive integers. total must be >= 0 and in whole pennies
    (round it first). Extra pennies go to the first amounts.
    Raises ValueError otherwise.
    """
'''
money_module = ExternalModule(
    {"split_evenly": split_evenly, "split_by_shares": split_by_shares}, stubs=STUBS
)
