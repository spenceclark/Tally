"""`settle`, offline: the extractor's two possible outputs, and what the pipeline does with each."""

from pydantic_ai import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from tally.agents.extractor import extractor
from tally.agents.settler import settler
from tally.models import NeedsClarification
from tally.pipeline import settle


def must_not_run(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
    raise AssertionError("the settler ran, but there was no ledger to settle")


def ask_about_the_uber(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    [tool] = [t for t in info.output_tools if t.name.endswith("NeedsClarification")]
    return ModelResponse(parts=[ToolCallPart(tool.name, {"questions": ["How much was the Uber?"]})])


async def test_questions_come_back_without_settling() -> None:
    with (
        extractor.override(model=FunctionModel(ask_about_the_uber)),
        settler.override(model=FunctionModel(must_not_run)),
    ):
        result = await settle("Bob paid for the Uber for him and Alice")
    assert result == NeedsClarification(questions=["How much was the Uber?"])
