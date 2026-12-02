from decimal import Decimal

import pytest
from pydantic_ai import UnexpectedModelBehavior
from pydantic_ai.models.test import TestModel

from tally.agents.extractor import amounts_in, extractor
from tally.deps import TallyDeps


def make_ledger(**overrides: object) -> dict[str, object]:
    fields: dict[str, object] = {
        "people": ["Alice", "Bob"],
        "expenses": [
            {
                "description": "dinner",
                "amount": "84.00",
                "paid_by": "Alice",
                "split_between": ["Alice", "Bob"],
            }
        ],
        "currency": "GBP",
    }
    return fields | overrides


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Dinner was £84", {"84"}),
        ("taxi £12.5", {"12.5"}),
        ("The villa was £1,200", {"1200"}),
        ("Flights £1,200.50", {"1200.50"}),
        ("Dinner £84, taxi £12", {"84", "12"}),  # a comma after a number isn't a separator
        ("No money here", set[str]()),
    ],
    ids=["plain", "decimal", "thousands", "thousands-decimal", "list", "none"],
)
def test_amounts_in(text: str, expected: set[str]) -> None:
    assert amounts_in(text) == {Decimal(n) for n in expected}


async def test_invented_amount_is_rejected() -> None:
    args = make_ledger(
        expenses=[
            {
                "description": "dinner",
                "amount": "85.00",
                "paid_by": "Alice",
                "split_between": ["Alice", "Bob"],
            }
        ]
    )
    deps = TallyDeps()
    with (
        extractor.override(model=TestModel(custom_output_args=args)),
        pytest.raises(UnexpectedModelBehavior),
    ):
        await extractor.run("Dinner was £84, Alice paid, split with Bob", deps=deps)
    assert deps.ledger is None


async def test_grounded_ledger_is_stored_on_deps() -> None:
    ledger = make_ledger()
    deps = TallyDeps()
    with extractor.override(model=TestModel(custom_output_args=ledger)):
        await extractor.run("Dinner was £84, Alice paid, split with Bob", deps=deps)
    assert deps.ledger is not None
    assert deps.ledger.total == Decimal("84.00")
    assert deps.ledger.people == ["Alice", "Bob"]
