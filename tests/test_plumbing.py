"""Smoke tests: prove each library is installed and wired. No API key or network needed.

These deliberately don't touch your TODOs. Add your own tests alongside, e.g.:
- test_money.py  : money.split_evenly (pure Python, write these first)
- test_models.py : Pydantic validators reject bad data (pure, fast, no LLM)
- test_agents.py : agents under `agent.override(model=TestModel())` / `FunctionModel`
"""

from decimal import Decimal
from pathlib import Path

import logfire
import pytest
from pydantic import BaseModel, ValidationError
from pydantic_ai import Agent, ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness import CodeMode, SubAgent, SubAgents
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import EqualsExpected
from pydantic_monty import AsyncMonty, ExternalModule

from tally.agents.assistant import assistant
from tally.settings import Settings


def test_pydantic_validates() -> None:
    class Point(BaseModel):
        x: int

    assert Point.model_validate({"x": "3"}).x == 3
    with pytest.raises(ValidationError):
        Point.model_validate({"x": "nope"})


def test_settings_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.delenv("TALLY_MODEL", raising=False)
    assert Settings().model.startswith("anthropic:")


async def test_monty_runs_code() -> None:
    async with AsyncMonty() as pool, pool.checkout() as session:
        assert await session.feed_run("x * 2", inputs={"x": 21}) == 42


async def test_agent_runs_with_test_model() -> None:
    agent = Agent(TestModel(), name="smoke_agent", output_type=int)
    result = await agent.run("give me a number")
    assert isinstance(result.output, int)


def test_project_agents_import_without_api_key() -> None:
    # defer_model_check=True lets agents be built at import time with no key set.
    # Importing the assistant imports the extractor and settler too.
    assert assistant.name == "assistant"


def _last_tool_return(messages: list[ModelMessage]) -> ToolReturnPart | None:
    returns = [p for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]
    return returns[-1] if returns else None


HALVE_STUBS = """\
from decimal import Decimal

def halve(x: Decimal) -> Decimal: ...
"""

CODE = """\
import maths
from decimal import Decimal

maths.halve(Decimal("10.10")) + await get_one()
"""


async def test_harness_code_mode_runs_code_in_monty() -> None:
    """A scripted 'model' calls run_code; the code calls a tool AND a host module."""

    def halve(x: Decimal) -> Decimal:
        return x / 2

    maths = ExternalModule({"halve": halve}, stubs=HALVE_STUBS)

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool_return = _last_tool_return(messages)
        if tool_return is None:
            return ModelResponse(parts=[ToolCallPart("run_code", {"code": CODE})])
        return ModelResponse(parts=[TextPart(str(tool_return.content))])

    agent = Agent(FunctionModel(script), capabilities=[CodeMode(external_modules={"maths": maths})])

    @agent.tool_plain
    def get_one() -> int:
        """Return one."""
        return 1

    result = await agent.run("go")
    assert result.output == "6.05"


async def test_harness_sub_agents_delegate() -> None:
    child = Agent(
        TestModel(custom_output_text="hello from child"), name="child", description="Says hello."
    )

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool_return = _last_tool_return(messages)
        if tool_return is None:
            args = {"agent_name": "child", "task": "say hello"}
            return ModelResponse(parts=[ToolCallPart("delegate_task", args)])
        return ModelResponse(parts=[TextPart(str(tool_return.content))])

    parent = Agent(FunctionModel(script), capabilities=[SubAgents(agents=[SubAgent(child)])])
    result = await parent.run("delegate please")
    assert "hello from child" in result.output


async def test_evals_run() -> None:
    dataset = Dataset[int, int, None](
        name="smoke",
        cases=[Case(name="double_2", inputs=2, expected_output=4)],
        evaluators=[EqualsExpected()],
    )

    async def double(x: int) -> int:
        return x * 2

    report = await dataset.evaluate(double, progress=False)
    assert report.averages() is not None


def test_logfire_configures_locally() -> None:
    logfire.configure(send_to_logfire=False, console=False)
    with logfire.span("smoke test span"):
        logfire.info("hello from tests")
