"""Multi-agent pattern 2 - delegation with the harness's `SubAgents`.

The assistant is the conversational front door ("who owes the most?"). `SubAgents` gives it
a single `delegate_task(agent_name, task)` tool, plus a roster of specialists in its
instructions. Each delegation is a fresh run of that agent with its own message history.
The parent's `deps` and `usage` are forwarded, so the extractor's ledger reaches the settler
and the token/cost totals cover the whole tree.

Compare with tally/pipeline.py: there *your code* picks the order; here *the model* does.
"""

from pydantic_ai import Agent
from pydantic_ai.capabilities import Caching
from pydantic_ai_harness import SubAgent, SubAgents

from tally.agents.extractor import extractor
from tally.agents.settler import settler
from tally.deps import TallyDeps
from tally.settings import get_settings

assistant = Agent(
    get_settings().model,
    name="assistant",
    deps_type=TallyDeps,
    output_type=str,
    # TODO: instructions. Friendly and brief. For any numbers: delegate to `extractor` with
    # the user's text *verbatim* (its grounding check compares amounts against that task
    # text), then to `settler`. Never do the sums yourself.
    # Follow-ups (tally/chat.py): the conversation is restored from the store and the ledger
    # from its metadata, so if the user only asks a question about it, go straight to
    # `settler`. Re-extract only when they describe new spending.
    instructions="TODO",
    capabilities=[
        Caching(),
        SubAgents(
            agents=[
                # TODO (optional): per-delegate budgets, e.g. SubAgent(settler, max_calls=2,
                #      timeout_seconds=120, usage_limits=UsageLimits(request_limit=10)).
                SubAgent(extractor),
                SubAgent(settler),
            ],
        ),
    ],
    defer_model_check=True,
)
