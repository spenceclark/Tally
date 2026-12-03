"""The eval dataset: cases with known right answers, and the evaluators that score them.

Why evals and not just tests: the agents are non-deterministic. A unit test asks "is this
code correct?"; an eval asks "how often does the *system* get it right, and is it getting
better or worse as I change prompts/models?".

Three kinds of evaluator, on purpose:
- deterministic   NetBalancesMatch: exact ground truth, the one that really matters
- LLM-as-judge    LLMJudge: subjective quality (is the explanation clear?)
- trace-based     HasMatchingSpan: did the settler actually run code in Monty? This reads
                  the OpenTelemetry spans Logfire recorded during the case. Logfire and evals
                  working together.
"""

from dataclasses import dataclass
from decimal import Decimal

from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import (
    EvaluationReason,
    Evaluator,
    EvaluatorContext,
    HasMatchingSpan,
    LLMJudge,
)

from tally.models import Settlement, Transfer
from tally.settings import get_settings


@dataclass
class CaseMeta:
    """Per-case metadata. Shows up in reports; handy for slicing results."""

    difficulty: str  # e.g. "easy" | "medium" | "hard"


@dataclass
class NetBalancesMatch(Evaluator[str, Settlement, CaseMeta]):
    """Pass if everyone ends up with the same net balance as the expected answer.

    Compare *net balances*, not the transfer list: there's often more than one valid set of
    transfers for the same outcome.
    """

    def evaluate(self, ctx: EvaluatorContext[str, Settlement, CaseMeta]) -> EvaluationReason:
        if ctx.expected_output is None:
            return EvaluationReason(value=False, reason="case has no expected output")
        expected = ctx.expected_output.net_balances()
        actual = ctx.output.net_balances()
        if expected == actual:
            return EvaluationReason(value=True)
        return EvaluationReason(value=False, reason=f"expected {expected}, got {actual}")


def expected(*transfers: tuple[str, str, str]) -> Settlement:
    """The right answer, e.g. expected(("Bob", "Alice", "20.00"))."""
    return Settlement(
        transfers=[
            Transfer(from_person=f, to_person=t, amount=Decimal(a)) for f, t, a in transfers
        ],
        explanation="(expected answer)",
    )


def build_dataset() -> Dataset[str, Settlement, CaseMeta]:
    """Assemble the dataset."""

    cases = [
        Case(
            name="even_split",
            inputs="Alice paid £60 for dinner for Alice, Bob and Cara.",
            expected_output=expected(("Bob", "Alice", "20.00"), ("Cara", "Alice", "20.00")),
            metadata=CaseMeta(difficulty="easy"),
        ),
        Case(
            name="all_square",
            inputs="Alice paid £20 for Bob's lunch and Bob paid £20 for Alice's lunch.",
            expected_output=expected(),
            metadata=CaseMeta(difficulty="easy"),
        ),
        Case(
            name="payer_not_sharing",
            inputs="I'm Alice. I got the concert tickets for Bob and Cara, £45 each.",
            expected_output=expected(("Bob", "Alice", "45.00"), ("Cara", "Alice", "45.00")),
            metadata=CaseMeta(difficulty="medium"),
        ),
        Case(
            name="pennies",
            inputs="Alice paid £10 for snacks for Alice, Bob and Cara.",
            expected_output=expected(("Bob", "Alice", "3.33"), ("Cara", "Alice", "3.33")),
            metadata=CaseMeta(difficulty="medium"),
        ),
        Case(
            name="chain",
            inputs=(
                "Alice paid £30 for lunch for Alice and Bob. "
                "Bob paid £30 for the cinema for Bob and Cara."
            ),
            expected_output=expected(("Cara", "Alice", "15.00")),
            metadata=CaseMeta(difficulty="medium"),
        ),
        Case(
            name="readme",
            inputs=(
                "Dinner was £84, Alice paid, split between all four of us. Bob got the taxi "
                "home for him and Cara, £18. Dan bought the wine, £30, but Cara doesn't drink."
            ),
            expected_output=expected(
                ("Cara", "Alice", "30.00"), ("Bob", "Alice", "22.00"), ("Dan", "Alice", "1.00")
            ),
            metadata=CaseMeta(difficulty="medium"),
        ),
        Case(
            name="weekend",
            inputs=(
                "Weekend away: Alice paid £300 for the cottage, Bob did the food shop for £90, "
                "Cara paid £30 for petrol. Split between Alice, Bob and Cara."
            ),
            expected_output=expected(("Cara", "Alice", "110.00"), ("Bob", "Alice", "50.00")),
            metadata=CaseMeta(difficulty="hard"),
        ),
        Case(
            name="whatsapp",
            inputs=(
                "ok so friday Dan got pizzas, 36 quid, for me him and Erin. Erin covered drinks "
                "£24.60 just her and Dan. sat I paid parking 9.00 for all 3 of us - Priya"
            ),
            expected_output=expected(("Priya", "Dan", "6.00"), ("Erin", "Dan", "2.70")),
            metadata=CaseMeta(difficulty="hard"),
        ),
    ]
    return Dataset[str, Settlement, CaseMeta](
        name="tally",
        cases=cases,
        evaluators=[
            NetBalancesMatch(),
            LLMJudge(
                rubric="The explanation is short and a non-technical person could follow it",
                model=get_settings().judge_model,
            ),
            HasMatchingSpan(
                query={"name_equals": "execute_tool run_code"},
                evaluation_name="used_sandbox",
            ),
        ],
    )
