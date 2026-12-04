"""App configuration via pydantic-settings.

Values come from (highest priority first): real environment variables, then `.env`,
then the defaults below. Tally-specific vars use the `TALLY_` prefix.
"""

import os
from functools import cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TALLY_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    model: str = Field(
        default="anthropic:claude-sonnet-5-5",
        description="pydantic-ai model string used by the agents ('provider:model').",
    )
    judge_model: str = Field(
        default="anthropic:claude-haiku-5-5",
        description="Model used by LLMJudge in the evals. Cheaper is fine.",
    )
    environment: str = Field(default="dev", description="Logfire environment tag.")
    data_dir: Path = Field(
        default=Path(".tally"),
        description="Local state: the DBOS workflow journal and the conversation store (SQLite).",
    )

    # Read without the TALLY_ prefix so the standard variable name works.
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
    # Logfire reads LOGFIRE_TOKEN from os.environ only, never from `.env`. Reading it here lets
    # `setup_observability` pass it on, so traces are sent however the process was started.
    logfire_token: SecretStr | None = Field(default=None, validation_alias="LOGFIRE_TOKEN")

    def export_provider_keys(self) -> None:
        """pydantic-ai reads provider keys from os.environ, not from this object.

        If the key only lives in `.env`, copy it into the process environment.
        """
        if self.anthropic_api_key is not None:
            os.environ.setdefault("ANTHROPIC_API_KEY", self.anthropic_api_key.get_secret_value())


@cache
def get_settings() -> Settings:
    """Load settings once per process."""
    return Settings()
