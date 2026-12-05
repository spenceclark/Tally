"""Eval runner - `uv run tally eval` calls `run_evals()`."""

from pydantic_evals.reporting import EvaluationReport

from tally.evals.dataset import CaseMeta, Output, build_dataset
from tally.pipeline import settle


async def run_evals(*, max_concurrency: int = 3) -> bool:
    """Run the dataset, print the report, and return whether every case passed."""
    dataset = build_dataset()
    report = await dataset.evaluate(settle, name="tally", max_concurrency=max_concurrency)
    report.print(include_input=True, include_output=True, include_reasons=True)
    return print_summary(report)


def print_summary(report: EvaluationReport[str, Output, CaseMeta]) -> bool:
    """One clear verdict under the table.

    The table's averages only cover cases that finished. A case that raised (the extractor ran
    out of retries, say) is listed separately under "Case Failures", and is easy to miss.
    """
    total = len(report.cases) + len(report.failures)
    problems: dict[str, list[str]] = {}  # case name -> what went wrong
    for failure in report.failures:
        problems[failure.name] = ["raised an error (see Case Failures above)"]
    for case in report.cases:
        failed = [name for name, result in case.assertions.items() if not result.value]
        if failed:
            problems[case.name] = [f"{name} failed" for name in failed]

    if not problems:
        print(f"\nPASSED: all {total} cases")
        return True
    print(f"\nFAILED: {len(problems)} of {total} cases")
    for name, reasons in problems.items():
        print(f"  {name}: {', '.join(reasons)}")
    return False
