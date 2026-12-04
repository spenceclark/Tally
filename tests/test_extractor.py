from decimal import Decimal

import pytest
from pydantic_ai import ModelMessage, ModelResponse, ToolCallPart, UnexpectedModelBehavior
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from tally.agents.extractor import allowed_amounts, amounts_in, extractor
from tally.deps import TallyDeps
from tally.models import Ledger, NeedsClarification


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


def test_allowed_amounts_include_quantity_times_price() -> None:
    allowed = allowed_amounts("I used 50 litres of petrol at £1.92 a litre")
    assert Decimal("96") in allowed  # 50 x 1.92, and 96 matches 96.00
    assert {Decimal("50"), Decimal("1.92")} <= allowed  # the written numbers still count
    assert Decimal("97") not in allowed  # an amount that's neither is still rejected


async def test_quantity_times_price_is_grounded() -> None:
    petrol = {
        "description": "Petrol, 50 litres x £1.92",
        "amount": "96.00",
        "paid_by": "Alice",
        "split_between": ["Alice", "Bob"],
    }
    deps = TallyDeps()
    with extractor.override(model=TestModel(custom_output_args=make_ledger(expenses=[petrol]))):
        await extractor.run("Alice used 50 litres of petrol at £1.92, shared with Bob", deps=deps)
    assert deps.ledger is not None
    assert deps.ledger.total == Decimal("96.00")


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


def ask(*questions: str) -> FunctionModel:
    """A model that answers with `NeedsClarification` instead of a ledger."""

    def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        [tool] = [t for t in info.output_tools if t.name.endswith("NeedsClarification")]
        return ModelResponse(parts=[ToolCallPart(tool.name, {"questions": list(questions)})])

    return FunctionModel(respond)


async def test_questions_skip_grounding_and_clear_the_old_ledger() -> None:
    # A chat that continues starts with the previous ledger loaded on deps.
    deps = TallyDeps(ledger=Ledger.model_validate(make_ledger()))
    with extractor.override(model=ask("How much was the Uber?")):
        result = await extractor.run("Bob paid for the Uber for him and Alice", deps=deps)
    assert result.output == NeedsClarification(questions=["How much was the Uber?"])
    assert deps.ledger is None  # so the settler can't settle the old one by mistake


async def test_assumptions_are_kept_with_the_ledger() -> None:
    guess = "Dinner split between Alice and Bob, since no one else is mentioned."
    deps = TallyDeps()
    with extractor.override(model=TestModel(custom_output_args=make_ledger(assumptions=[guess]))):
        await extractor.run("Dinner was £84, Alice paid", deps=deps)
    assert deps.ledger is not None
    assert deps.ledger.assumptions == [guess]
