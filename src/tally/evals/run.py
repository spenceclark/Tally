"""Eval runner (plumbing, done). `uv run tally eval` calls `run_evals()`."""

from tally.evals.dataset import build_dataset
from tally.pipeline import settle


async def run_evals(*, max_concurrency: int = 3) -> None:
    dataset = build_dataset()
    report = await dataset.evaluate(settle, name="tally", max_concurrency=max_concurrency)
    report.print(include_input=True, include_output=True, include_reasons=True)
