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

from pydantic_evals import Dataset
from pydantic_evals.evaluators import Evaluator, EvaluatorContext

from tally.models import Settlement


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

    def evaluate(self, ctx: EvaluatorContext[str, Settlement, CaseMeta]) -> bool:
        # TODO: `ctx.output.net_balances() == ctx.expected_output.net_balances()`
        #       (handle `ctx.expected_output is None`).
        raise NotImplementedError("TODO: NetBalancesMatch.evaluate")


def build_dataset() -> Dataset[str, Settlement, CaseMeta]:
    """Assemble the dataset.

    TODO:
      cases = [
          Case(name="even_split_dinner", inputs="Alice paid £60 for dinner for Alice, Bob, Cara",
               expected_output=Settlement(...), metadata=CaseMeta(difficulty="easy")),
          ...  # aim for 6-10: uneven splits, someone who only paid, pennies that don't
               # divide evenly, three-person chains, messy WhatsApp-style text.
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
    Imports you'll need: Case (pydantic_evals), LLMJudge / HasMatchingSpan
    (pydantic_evals.evaluators), get_settings (tally.settings). The span name is verified:
    pydantic-ai names tool spans "execute_tool <tool>", and Monty's "session" and "run code"
    spans nest under it.

    Bonus: `dataset.to_file("cases.yaml")` / `Dataset.from_file(...)` to keep cases in YAML.
    """
    raise NotImplementedError("TODO: build_dataset")
