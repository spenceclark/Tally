from decimal import Decimal

import pytest
from pydantic_ai import (
    Agent,
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness import CodeMode

from tally.money import money_module, split_by_shares, split_evenly


def test_simple_split() -> None:
    assert split_evenly(Decimal("9.00"), 3) == [Decimal("3.00"), Decimal("3.00"), Decimal("3.00")]


def test_leftover_front() -> None:
    assert split_evenly(Decimal("10.00"), 3) == [Decimal("3.34"), Decimal("3.33"), Decimal("3.33")]


def test_four_leftovers() -> None:
    assert split_evenly(Decimal("10.00"), 6) == [
        Decimal("1.67"),
        Decimal("1.67"),
        Decimal("1.67"),
        Decimal("1.67"),
        Decimal("1.66"),
        Decimal("1.66"),
    ]


def test_oneway() -> None:
    assert split_evenly(Decimal("5.34"), 1) == [Decimal("5.34")]


def test_zero_ways_is_rejected() -> None:
    with pytest.raises(ValueError, match="ways"):
        split_evenly(Decimal("5.00"), 0)


def test_negative_total_is_rejected() -> None:
    with pytest.raises(ValueError, match="negative total"):
        split_evenly(Decimal("-5.00"), 3)


def test_non_penny_total_is_rejected() -> None:
    with pytest.raises(ValueError, match="whole pennies"):
        split_evenly(Decimal("5.001"), 3)


@pytest.mark.parametrize(
    ("total", "ways"),
    [("10.00", 3), ("0.01", 4), ("100.00", 7), ("84.00", 4), ("12.34", 5)],
)
def test_parts_add_up_exactly(total: str, ways: int) -> None:
    parts = split_evenly(Decimal(total), ways)
    assert len(parts) == ways
    assert sum(parts) == Decimal(total)


# ---------------------------------------------------------------- split_by_shares


def test_shares_split_in_proportion() -> None:
    # The second round of shots: Hattie and Eve had 2 each, Colin and Ben 1 each.
    assert split_by_shares(Decimal("12.00"), [2, 2, 1, 1]) == [
        Decimal("4.00"),
        Decimal("4.00"),
        Decimal("2.00"),
        Decimal("2.00"),
    ]


def test_shares_leftover_pennies_go_to_the_front() -> None:
    # 14.00 in sixths is 2.333...: each rounds down, then the 2 spare pennies go to the front.
    split = split_by_shares(Decimal("14.00"), [2, 2, 1, 1])
    assert split == [Decimal("4.67"), Decimal("4.67"), Decimal("2.33"), Decimal("2.33")]
    assert sum(split) == Decimal("14.00")


@pytest.mark.parametrize(
    ("total", "ways"),
    [("9.00", 3), ("10.00", 3), ("10.00", 6), ("0.05", 4), ("84.00", 4)],
)
def test_equal_shares_match_split_evenly(total: str, ways: int) -> None:
    """Old ledgers (no shares) must come out exactly as before."""
    assert split_by_shares(Decimal(total), [1] * ways) == split_evenly(Decimal(total), ways)


@pytest.mark.parametrize(
    ("total", "shares", "message"),
    [
        ("10.00", [], "positive integers"),
        ("10.00", [1, 0], "positive integers"),
        ("10.00", [2, -1], "positive integers"),
        ("-1.00", [1, 1], "negative"),
        ("10.005", [1], "whole pennies"),
    ],
    ids=["no-shares", "zero-share", "negative-share", "negative-total", "sub-penny"],
)
def test_bad_share_splits_are_rejected(total: str, shares: list[int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        split_by_shares(Decimal(total), shares)


# ---------------------------------------------------------------- inside the Monty sandbox

SHARES_CODE = """\
import money
from decimal import Decimal

[str(x) for x in money.split_by_shares(Decimal("14.00"), [2, 2, 1, 1])]
"""


async def test_the_sandbox_can_call_split_by_shares() -> None:
    """The settler's code runs in Monty, so the function must be registered on `money_module`
    as well as described in STUBS. A scripted model runs the code; we read what came back."""

    def script(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        returns = [p for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]
        if not returns:
            return ModelResponse(parts=[ToolCallPart("run_code", {"code": SHARES_CODE})])
        return ModelResponse(parts=[TextPart(str(returns[-1].content))])

    agent = Agent(
        FunctionModel(script), capabilities=[CodeMode(external_modules={"money": money_module})]
    )
    result = await agent.run("go")
    assert result.output == "['4.67', '4.67', '2.33', '2.33']"
