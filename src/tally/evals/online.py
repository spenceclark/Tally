"""Evaluators for live traffic: no expected output, so they judge the reply on its own."""

from dataclasses import dataclass

from pydantic_evals.evaluators import Evaluator, EvaluatorContext, LLMJudge

from tally.settings import get_settings


@dataclass
class Brief(Evaluator[object, str]):
    """The reply is short enough to read on a phone: at most 120 words."""

    max_words: int = 120

    def evaluate(self, ctx: EvaluatorContext[object, str]) -> bool:
        return len(ctx.output.split()) <= self.max_words


reply_judge = LLMJudge(
    rubric=(
        "The reply directly answers the user's question, using plain words a "
        "non-technical person would understand. Short replies are good; don't "
        "mark a reply down for being brief."
    ),
    model=get_settings().judge_model,
)
