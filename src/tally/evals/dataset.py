"""The eval dataset: cases with known right answers, and the evaluators that score them.

Four kinds of evaluator:
- deterministic   NetBalancesMatch: exact ground truth, the one that really matters
- LLM-as-judge    LLMJudge: subjective quality (is the explanation clear?)
- trace-based     HasMatchingSpan: did the settler actually run code in Monty? This reads
                  the OpenTelemetry spans Logfire recorded during the case. Logfire and evals
                  working together.
- type check      IsInstance: for cases where the right answer is to ask, not to settle.

NetBalancesMatch and HasMatchingSpan only make sense when the pipeline settles, so they're
attached to those cases (`SETTLES`). Only the LLM judge applies to every case.
"""

from dataclasses import dataclass
from decimal import Decimal

from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import (
    EvaluationReason,
    Evaluator,
    EvaluatorContext,
    HasMatchingSpan,
    IsInstance,
    LLMJudge,
)

from tally.models import NeedsClarification, Settlement, Transfer
from tally.settings import get_settings


@dataclass
class CaseMeta:
    """Per-case metadata. Shows up in reports; handy for slicing results."""

    difficulty: str  # e.g. "easy" | "medium" | "hard"


type Output = Settlement | NeedsClarification


@dataclass
class NetBalancesMatch(Evaluator[str, Output, CaseMeta]):
    """Pass if everyone ends up with the same net balance as the expected answer.

    Compare *net balances*, not the transfer list: there's often more than one valid set of
    transfers for the same outcome.
    """

    def evaluate(self, ctx: EvaluatorContext[str, Output, CaseMeta]) -> EvaluationReason:
        expected, actual = ctx.expected_output, ctx.output
        if not isinstance(expected, Settlement):
            return EvaluationReason(value=False, reason="case has no expected settlement")
        if isinstance(actual, NeedsClarification):
            return EvaluationReason(
                value=False, reason=f"asked instead of settling: {actual.questions}"
            )
        expected_balances = expected.net_balances()
        actual_balances = actual.net_balances()
        if expected_balances == actual_balances:
            return EvaluationReason(value=True)
        return EvaluationReason(
            value=False, reason=f"expected {expected_balances}, got {actual_balances}"
        )


def expected_result(*transfers: tuple[str, str, str]) -> Settlement:
    """The right answer, e.g. expected_result(("Bob", "Alice", "20.00"))."""
    return Settlement(
        transfers=[
            Transfer(from_person=f, to_person=t, amount=Decimal(a)) for f, t, a in transfers
        ],
        explanation="(expected answer)",
    )


# For cases where the pipeline should settle: the right balances, worked out in the sandbox.
SETTLES = (
    NetBalancesMatch(),
    HasMatchingSpan(
        query={"name_equals": "execute_tool run_code"},
        evaluation_name="used_sandbox",
    ),
)


def build_dataset() -> Dataset[str, Output, CaseMeta]:
    """Assemble the dataset."""

    cases: list[Case[str, Output, CaseMeta]] = [
        Case(
            name="even_split",
            inputs="Alice paid £60 for dinner for Alice, Bob and Cara.",
            expected_output=expected_result(("Bob", "Alice", "20.00"), ("Cara", "Alice", "20.00")),
            evaluators=SETTLES,
            metadata=CaseMeta(difficulty="easy"),
        ),
        Case(
            name="all_square",
            inputs="Alice paid £20 for Bob's lunch and Bob paid £20 for Alice's lunch.",
            expected_output=expected_result(),
            evaluators=SETTLES,
            metadata=CaseMeta(difficulty="easy"),
        ),
        Case(
            name="missing_amount",
            inputs="Bob paid for the Uber for him and Alice; Alice got dinner, £40.",
            evaluators=[IsInstance(type_name="NeedsClarification")],
            metadata=CaseMeta(difficulty="medium"),
        ),
        Case(
            # The second round has no price. Reusing £4.50 from the first would be a guess.
            name="missing_price",
            inputs=(
                "Alice got the first round, 3 pints at £4.50 each, for Alice, Bob and Cara. "
                "Then Bob got another round of 3 pints."
            ),
            evaluators=[IsInstance(type_name="NeedsClarification")],
            metadata=CaseMeta(difficulty="medium"),
        ),
        Case(
            name="payer_not_sharing",
            inputs="I'm Alice. I got the concert tickets for Bob and Cara, £45 each.",
            expected_output=expected_result(("Bob", "Alice", "45.00"), ("Cara", "Alice", "45.00")),
            evaluators=SETTLES,
            metadata=CaseMeta(difficulty="medium"),
        ),
        Case(
            name="pennies",
            inputs="Alice paid £10 for snacks for Alice, Bob and Cara.",
            expected_output=expected_result(("Bob", "Alice", "3.33"), ("Cara", "Alice", "3.33")),
            evaluators=SETTLES,
            metadata=CaseMeta(difficulty="medium"),
        ),
        Case(
            name="chain",
            inputs=(
                "Alice paid £30 for lunch for Alice and Bob. "
                "Bob paid £30 for the cinema for Bob and Cara."
            ),
            expected_output=expected_result(("Cara", "Alice", "15.00")),
            evaluators=SETTLES,
            metadata=CaseMeta(difficulty="medium"),
        ),
        Case(
            name="readme",
            inputs=(
                "Dinner was £84, Alice paid, split between all four of us. Bob got the taxi "
                "home for him and Cara, £18. Dan bought the wine, £30, but Cara doesn't drink."
            ),
            expected_output=expected_result(
                ("Cara", "Alice", "30.00"), ("Bob", "Alice", "22.00"), ("Dan", "Alice", "1.00")
            ),
            evaluators=SETTLES,
            metadata=CaseMeta(difficulty="medium"),
        ),
        Case(
            name="weekend",
            inputs=(
                "Weekend away: Alice paid £300 for the cottage, Bob did the food shop for £90, "
                "Cara paid £30 for petrol. Split between Alice, Bob and Cara."
            ),
            expected_output=expected_result(("Cara", "Alice", "110.00"), ("Bob", "Alice", "50.00")),
            evaluators=SETTLES,
            metadata=CaseMeta(difficulty="hard"),
        ),
        Case(
            # Amounts the message never writes out: 40 x 1.80 = 72.00 and 2 x 7.50 = 15.00.
            name="road_trip",
            inputs=(
                "Alice drove: 40 litres of petrol at £1.80 a litre. Bob got lunch, £27. "
                "Cara bought 2 bottles of wine at £7.50 each. Split everything between "
                "Alice, Bob and Cara."
            ),
            expected_output=expected_result(("Cara", "Alice", "23.00"), ("Bob", "Alice", "11.00")),
            evaluators=SETTLES,
            metadata=CaseMeta(difficulty="hard"),
        ),
        Case(
            # Weighted shares: 6 shots at £2, Hattie and Eve had 2 each (shares 2, 2, 1, 1).
            name="uneven_round",
            inputs=(
                "Hattie got 6 shots for £12. Hattie and Eve had 2 each, Colin and Ben had 1 each."
            ),
            expected_output=expected_result(
                ("Eve", "Hattie", "4.00"), ("Colin", "Hattie", "2.00"), ("Ben", "Hattie", "2.00")
            ),
            evaluators=SETTLES,
            metadata=CaseMeta(difficulty="hard"),
        ),
        Case(
            # Journey legs: £40 there for Dave and Cara, £40 back for all four (shares 3, 3, 1, 1).
            name="petrol_legs",
            inputs=(
                "I'm Dave. I drove us there and back and the petrol was £80. Alice and Bob got "
                "the train there and only came back with me and Cara."
            ),
            expected_output=expected_result(
                ("Cara", "Dave", "30.00"), ("Alice", "Dave", "10.00"), ("Bob", "Dave", "10.00")
            ),
            evaluators=SETTLES,
            metadata=CaseMeta(difficulty="hard"),
        ),
        Case(
            name="whatsapp",
            inputs=(
                "ok so friday Dan got pizzas, 36 quid, for me him and Erin. Erin covered drinks "
                "£24.60 just her and Dan. sat I paid parking 9.00 for all 3 of us - Priya"
            ),
            expected_output=expected_result(("Priya", "Dan", "6.00"), ("Erin", "Dan", "2.70")),
            evaluators=SETTLES,
            metadata=CaseMeta(difficulty="hard"),
        ),
    ]
    return Dataset[str, Output, CaseMeta](
        name="tally",
        cases=cases,
        evaluators=[
            LLMJudge(
                rubric=(
                    "Whatever the output tells the user (an explanation, or questions to "
                    "answer) is short and a non-technical person could follow it"
                ),
                model=get_settings().judge_model,
            ),
        ],
    )
