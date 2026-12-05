from decimal import Decimal

import pytest
from pydantic import ValidationError

from tally.models import Expense, Ledger, Settlement, Transfer


# Helper function to create a valid Expense instance with optional overrides.
def make_expense(**overrides: object) -> Expense:
    fields: dict[str, object] = {
        "description": "Lunch",
        "amount": Decimal("10.00"),
        "paid_by": "Alice",
        "split_between": ["Alice", "Bob"],
    }
    return Expense.model_validate(fields | overrides)


# Make sure a valid Expense instance can be built successfully
def test_valid_expense_builds() -> None:
    assert make_expense().amount == Decimal("10.00")


@pytest.mark.parametrize(
    ("overrides", "error_type"),
    [
        ({"split_between": []}, "too_short"),
        ({"split_between": ["Alice", "Alice"]}, "value_error"),
        ({"amount": Decimal("0.00")}, "greater_than"),
        ({"amount": Decimal("-5.00")}, "greater_than"),
        ({"amount": Decimal("10.005")}, "decimal_max_places"),
    ],
)
def test_invalid_expense_rejected(overrides: dict[str, object], error_type: str) -> None:
    with pytest.raises(ValidationError) as exc:
        make_expense(**overrides)
    assert exc.value.errors()[0]["type"] == error_type


def test_amount_accepts_a_numeric_string() -> None:
    # The LLM sends JSON, where amounts may arrive as strings. Pydantic converts them.
    assert make_expense(amount="12.50").amount == Decimal("12.50")


# Helper function to create a valid Transfer instance with optional overrides.
def make_transfer(**overrides: object) -> Transfer:
    fields: dict[str, object] = {
        "from_person": "Alice",
        "to_person": "Bob",
        "amount": Decimal("10.00"),
    }
    return Transfer.model_validate(fields | overrides)


def test_valid_transfer_builds() -> None:
    assert make_transfer().amount == Decimal("10.00")


def test_transfer_is_frozen() -> None:
    transfer = make_transfer()
    with pytest.raises(ValidationError) as exc:
        transfer.amount = Decimal("1.00")
    assert exc.value.errors()[0]["type"] == "frozen_instance"


@pytest.mark.parametrize(
    ("overrides", "error_type"),
    [
        ({"to_person": "Alice"}, "value_error"),
        ({"amount": Decimal("0.00")}, "greater_than"),
        ({"amount": Decimal("-5.00")}, "greater_than"),
        ({"amount": Decimal("10.005")}, "decimal_max_places"),
    ],
)
def test_invalid_transfer_rejected(overrides: dict[str, object], error_type: str) -> None:
    with pytest.raises(ValidationError) as exc:
        make_transfer(**overrides)
    assert exc.value.errors()[0]["type"] == error_type


# Helper function to create a valid Ledger instance with optional overrides.
def make_ledger(**overrides: object) -> Ledger:
    fields: dict[str, object] = {
        "people": ["Alice", "Bob"],
        "expenses": [expense_data()],
        "currency": "GBP",
    }
    return Ledger.model_validate(fields | overrides)


def test_valid_ledger_builds() -> None:
    assert make_ledger().expenses[0].amount == Decimal("10.00")


def expense_data(**overrides: object) -> dict[str, object]:
    """A valid expense as plain data, ready to drop into a ledger."""
    return make_expense(**overrides).model_dump()


@pytest.mark.parametrize(
    ("overrides", "error_type"),
    [
        ({"people": ["Alice"]}, "too_short"),
        ({"people": ["Alice", "Alice"]}, "value_error"),
        ({"expenses": []}, "too_short"),
        ({"expenses": [expense_data(paid_by="Cara")]}, "value_error"),
        ({"expenses": [expense_data(split_between=["Alice", "Cara"])]}, "value_error"),
        ({"currency": "£"}, "string_pattern_mismatch"),
        ({"currency": "gbp"}, "string_pattern_mismatch"),
    ],
    ids=[
        "one person",
        "duplicate people",
        "no expenses",
        "unknown payer",
        "unknown in split",
        "symbol",
        "lowercase",
    ],
)
def test_invalid_ledger_rejected(overrides: dict[str, object], error_type: str) -> None:
    with pytest.raises(ValidationError) as exc:
        make_ledger(**overrides)

    assert exc.value.errors()[0]["type"] == error_type


def test_total_adds_up() -> None:
    ledger = make_ledger(expenses=[expense_data(), expense_data(amount=Decimal("5.50"))])
    assert ledger.total == Decimal("15.50")


def test_total_is_serialised() -> None:
    assert make_ledger().model_dump()["total"] == Decimal("10.00")


def test_net_balances() -> None:
    readme = make_ledger(
        people=["Alice", "Bob", "Cara", "Dan"],
        expenses=[
            expense_data(
                description="dinner",
                amount="84.00",
                paid_by="Alice",
                split_between=["Alice", "Bob", "Cara", "Dan"],
            ),
            expense_data(
                description="taxi home",
                amount="18.00",
                paid_by="Bob",
                split_between=["Bob", "Cara"],
            ),
            expense_data(
                description="wine",
                amount="30.00",
                paid_by="Dan",
                split_between=["Alice", "Bob", "Dan"],  # Cara doesn't drink
            ),
        ],
    )
    net = readme.net_balances()
    assert net == {
        "Alice": Decimal("53.00"),
        "Bob": Decimal("-22.00"),
        "Cara": Decimal("-30.00"),
        "Dan": Decimal("-1.00"),
    }
    assert net == make_settlement().net_balances()


def test_pennies() -> None:
    readme = make_ledger(
        people=["Alice", "Bob", "Cara"],
        expenses=[
            expense_data(
                description="dinner",
                amount="10.00",
                paid_by="Alice",
                split_between=["Alice", "Bob", "Cara"],
            )
        ],
    )
    net = readme.net_balances()
    assert net == {
        "Alice": Decimal("6.66"),
        "Bob": Decimal("-3.33"),
        "Cara": Decimal("-3.33"),
    }


def test_all_square() -> None:
    readme = make_ledger(
        people=["Alice", "Bob"],
        expenses=[
            expense_data(
                description="dinner",
                amount="10.00",
                paid_by="Alice",
                split_between=["Alice", "Bob"],
            ),
            expense_data(
                description="taxi",
                amount="10.00",
                paid_by="Bob",
                split_between=["Alice", "Bob"],
            ),
        ],
    )
    net = readme.net_balances()
    assert net == {}


@pytest.mark.parametrize(
    "overrides",
    [
        {},  # the default ledger
        {  # pennies don't divide evenly
            "people": ["Alice", "Bob", "Cara"],
            "expenses": [expense_data(amount="10.00", split_between=["Alice", "Bob", "Cara"])],
        },
        {  # the payer isn't sharing, and an odd penny
            "people": ["Alice", "Bob", "Cara"],
            "expenses": [expense_data(amount="10.01", split_between=["Bob", "Cara"])],
        },
        {  # several payers, awkward amounts
            "people": ["Alice", "Bob", "Cara"],
            "expenses": [
                expense_data(amount="100.00", split_between=["Alice", "Bob", "Cara"]),
                expense_data(amount="33.33", paid_by="Bob", split_between=["Alice", "Cara"]),
                expense_data(amount="0.01", paid_by="Cara", split_between=["Alice", "Bob"]),
            ],
        },
    ],
    ids=["default", "uneven-pennies", "payer-not-sharing", "several-payers"],
)
def test_balances_sum_to_zero(overrides: dict[str, object]) -> None:
    assert sum(make_ledger(**overrides).net_balances().values()) == 0


def make_settlement(**overrides: object) -> Settlement:
    """Helper function to create a valid Settlement instance with optional overrides."""
    fields: dict[str, object] = {
        "transfers": [
            make_transfer(from_person="Cara", to_person="Alice", amount=Decimal("30.00")),
            make_transfer(from_person="Bob", to_person="Alice", amount=Decimal("22.00")),
            make_transfer(from_person="Dan", to_person="Alice", amount=Decimal("1.00")),
        ],
        "explanation": "Cara → Alice £30, Bob → Alice £22, Dan → Alice £1",
    }
    return Settlement.model_validate(fields | overrides)


def test_valid_settlement_builds() -> None:
    """Test that a valid settlement can be built and its transfers are correct."""
    settlement = make_settlement()
    assert settlement.transfers[0].amount == Decimal("30.00")
    assert settlement.transfers[1].amount == Decimal("22.00")
    assert settlement.transfers[2].amount == Decimal("1.00")


def test_settlement_output() -> None:
    """Test that the net balances of a settlement are calculated correctly."""
    settlement = make_settlement()
    assert settlement.net_balances() == {
        "Alice": Decimal("53"),
        "Bob": Decimal("-22"),
        "Cara": Decimal("-30"),
        "Dan": Decimal("-1"),
    }


def test_empty_settlement() -> None:
    """Test that an empty settlement has no net balances."""
    settlement = make_settlement(transfers=[])
    balances = settlement.net_balances()
    assert balances == {}


def test_equivalent_settlements_have_equal_balances() -> None:
    """Test that two different settlements with equivalent net balances are considered equal."""
    chain = make_settlement(
        transfers=[
            make_transfer(from_person="A", to_person="B", amount=Decimal("10.00")),
            make_transfer(from_person="B", to_person="C", amount=Decimal("10.00")),
        ]
    )
    direct = make_settlement(
        transfers=[
            make_transfer(from_person="A", to_person="C", amount=Decimal("10.00")),
        ]
    )
    assert chain.net_balances() == direct.net_balances()


# ---------------------------------------------------------------- weighted shares


def weighted(**weights: int) -> list[dict[str, object]]:
    """Shares as the model sends them, e.g. weighted(Eve=2, Colin=1)."""
    return [{"person": person, "weight": weight} for person, weight in weights.items()]


def test_shares_must_name_everyone_in_split_between() -> None:
    with pytest.raises(ValidationError, match="split_between"):
        make_expense(shares=[{"person": "Alice", "weight": 2}])  # Bob is missing
    with pytest.raises(ValidationError, match="split_between"):
        make_expense(shares=weighted(Alice=2, Bob=1, Cara=1))  # Cara isn't sharing

    with pytest.raises(ValidationError, match="only once"):
        make_expense(shares=[*weighted(Alice=2, Bob=1), {"person": "Bob", "weight": 3}])


def test_weights_follow_split_between_order() -> None:
    assert make_expense(shares=weighted(Bob=1, Alice=3)).weights() == [3, 1]
    assert make_expense().weights() == [1, 1]  # no shares: an even split


def test_net_balances_with_shares() -> None:
    """Petrol there and back, £80: Dave and Cara went both ways, Alice and Bob only came back."""
    ledger = make_ledger(
        people=["Dave", "Cara", "Alice", "Bob"],
        expenses=[
            expense_data(
                amount="80.00",
                paid_by="Dave",
                split_between=["Dave", "Cara", "Alice", "Bob"],
                shares=weighted(Dave=3, Cara=3, Alice=1, Bob=1),
            )
        ],
    )
    assert ledger.net_balances() == {
        "Dave": Decimal("50.00"),  # paid 80, his share is 30
        "Cara": Decimal("-30.00"),
        "Alice": Decimal("-10.00"),
        "Bob": Decimal("-10.00"),
    }
