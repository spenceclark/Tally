from decimal import Decimal

import pytest

from tally.money import split_evenly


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
