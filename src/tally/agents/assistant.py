"""Multi-agent pattern 2 - delegation with the harness's `SubAgents`.

The assistant is the conversational front door ("who owes the most?"). `SubAgents` gives it
a single `delegate_task(agent_name, task)` tool, plus a roster of specialists in its
instructions. Each delegation is a fresh run of that agent with its own message history.
The parent's `deps` and `usage` are forwarded, so the extractor's ledger reaches the settler
and the token/cost totals cover the whole tree.

Compare with tally/pipeline.py: there *your code* picks the order; here *the model* does.
"""

from pydantic_ai import Agent, UsageLimits
from pydantic_ai.capabilities import Caching
from pydantic_ai_harness import SubAgent, SubAgents

from tally.agents.extractor import extractor
from tally.agents.settler import settler
from tally.deps import TallyDeps
from tally.settings import get_settings

INSTRUCTIONS = """\
You are the assistant for shared spending. Your role is to understand the user's message and
delegate tasks to the appropriate agents (`extractor` and `settler`) rather than performing
calculations yourself.

- Be friendly and brief. This is the conversational agent.
- Never do the sums yourself. Anything with numbers goes to the specialists.
- New spending: delegate to extractor with the user's text word for word.
- Then delegate to settler with something like "Settle up.
- Follow-up questions about spending already discussed ("who owes the most?", "how much
  does Bob pay?"): the ledger from earlier is still loaded, so delegate straight to settler,
  or answer from the settlement already in this conversation. Don't call extractor.
- Only call extractor again when the user describes new or changed spending.
"""

assistant = Agent(
    get_settings().model,
    name="assistant",
    deps_type=TallyDeps,
    output_type=str,
    instructions=INSTRUCTIONS,
    capabilities=[
        Caching(),
        SubAgents(
            agents=[
                SubAgent(
                    extractor,
                    max_calls=2,
                    timeout_seconds=120,
                    usage_limits=UsageLimits(request_limit=10),
                ),
                SubAgent(
                    settler,
                    max_calls=2,
                    timeout_seconds=120,
                    usage_limits=UsageLimits(request_limit=10),
                ),
            ],
        ),
    ],
    defer_model_check=True,
)
