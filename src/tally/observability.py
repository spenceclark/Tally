"""Logfire bootstrap. Call `setup_observability()` once at process start (the CLI does).

What gets traced:
- every agent run, model request and tool call  (instrument_pydantic_ai)
- every Pydantic model validation               (instrument_pydantic)
- every Monty sandbox session: code, inputs, outputs, prints (instrument_monty)
- pydantic-evals runs automatically emit spans when Logfire is configured.
"""

import logfire

from tally.settings import get_settings

_configured = False


def setup_observability(*, send_to_logfire: bool | None = None) -> None:
    """Configure Logfire and turn on the integrations. Safe to call more than once.

    `send_to_logfire=None` means 'if-token-present': data is only sent when `.logfire/`
    (from `uvx logfire-cli wizard`) or LOGFIRE_TOKEN (environment or `.env`) exists.
    Tests pass `False`.
    """
    global _configured
    if _configured:
        return

    settings = get_settings()
    token = settings.logfire_token.get_secret_value() if settings.logfire_token else None
    logfire.configure(
        token=token,  # None: fall back to LOGFIRE_TOKEN in the environment, or .logfire/
        service_name="tally",
        environment=settings.environment,
        send_to_logfire="if-token-present" if send_to_logfire is None else send_to_logfire,
        console=False,  # flip to logfire.ConsoleOptions() to see spans in the terminal
    )
    logfire.instrument_pydantic_ai()
    # Hooks in when a model class is *defined*, so this has to run before
    # `tally.models` is imported. That's why cli.py imports the app modules lazily.
    logfire.instrument_pydantic()
    logfire.instrument_monty()  # must run before the first Monty pool is created

    _configured = True
