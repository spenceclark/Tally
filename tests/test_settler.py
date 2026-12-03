"""The settler's output validator, driven offline by a scripted TestModel.

`TestModel(call_tools=[])` skips the agent's tools (CodeMode's `run_code` would otherwise be
sent junk code) and replies straight away with `custom_output_args`. Everything after that
reply is real: Pydantic validation, then `check_balances`.
"""

import pytest
from pydantic_ai import ModelRequest, ToolReturnPart, UnexpectedModelBehavior, capture_run_messages
from pydantic_ai.models.test import TestModel

from tally.agents.settler import settler
from tally.deps import TallyDeps
from tally.models import Ledger


def readme_ledger() -> Ledger:
    """The README example: Alice +53, Bob -22, Cara -30, Dan -1."""
    everyone = ["Alice", "Bob", "Cara", "Dan"]
    return Ledger.model_validate(
        {
            "people": everyone,
            "currency": "GBP",
            "expenses": [
                {"description": "dinner", "amount": "84.00", "paid_by": "Alice",
                 "split_between": everyone},
                {"description": "taxi home", "amount": "18.00", "paid_by": "Bob",
                 "split_between": ["Bob", "Cara"]},
                {"description": "wine", "amount": "30.00", "paid_by": "Dan",
                 "split_between": ["Alice", "Bob", "Dan"]},
            ],
        }
    )  # fmt: skip


def settlement_args(bob_pays: str = "22.00") -> dict[str, object]:
    """The model's raw reply: the README transfers, with Bob's amount adjustable."""
    return {
        "transfers": [
            {"from_person": "Cara", "to_person": "Alice", "amount": "30.00"},
            {"from_person": "Bob", "to_person": "Alice", "amount": bob_pays},
            {"from_person": "Dan", "to_person": "Alice", "amount": "1.00"},
        ],
        "explanation": "Cara, Bob and Dan each pay Alice back.",
    }


def scripted(args: dict[str, object]) -> TestModel:
    return TestModel(call_tools=[], custom_output_args=args)


async def test_correct_settlement_is_accepted() -> None:
    with settler.override(model=scripted(settlement_args())):
        result = await settler.run("Settle up.", deps=TallyDeps(ledger=readme_ledger()))

    assert result.output.net_balances() == readme_ledger().net_balances()


async def test_wrong_settlement_is_retried_then_rejected() -> None:
    with (
        capture_run_messages() as messages,
        settler.override(model=scripted(settlement_args(bob_pays="20.00"))),
        pytest.raises(UnexpectedModelBehavior),
    ):
        await settler.run("Settle up.", deps=TallyDeps(ledger=readme_ledger()))

    # The model was told exactly what was wrong before the run gave up. A ModelRetry from an
    # output validator comes back to the model as the output tool's result, marked "retried".
    retries = [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.outcome == "retried"
    ]
    assert retries
    assert "Bob should be -22.00 but your transfers give -20.00" in str(retries[0])


async def test_settling_without_a_ledger_is_a_bug() -> None:
    with (
        settler.override(model=scripted(settlement_args())),
        pytest.raises(RuntimeError, match="run the extractor first"),
    ):
        await settler.run("Settle up.", deps=TallyDeps())
