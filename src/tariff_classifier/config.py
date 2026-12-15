"""Configuration read from environment variables (and a local, uncommitted .env file)."""

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        # "OPENAI_API_KEY=" (as in .env.example) means unset, not a blank key.
        env_ignore_empty=True,
        # Validation errors would otherwise echo every input, API keys included.
        hide_input_in_errors=True,
    )

    # repr=False: the URL usually embeds the database password.
    database_url: str = Field(repr=False)
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    # Embeddings for the search index (stage 5): build.nvidia.com, keys start with "nvapi-".
    nvidia_api_key: SecretStr | None = None
    # Second embedding model (stage 6): Voyage AI through MongoDB Atlas > AI Model APIs.
    voyage_api_key: SecretStr | None = None
    # Langfuse tracing is optional: it is on only when both keys are set.
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_base_url: str = "https://cloud.langfuse.com"


@lru_cache
def get_settings() -> Settings:
    """Settings for the running process, validated on first use (fails if something is missing)."""
    return Settings()
