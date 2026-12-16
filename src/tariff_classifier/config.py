"""Configuration read from environment variables (and a local, uncommitted .env file).

Three classes, so each process asks only for what it uses:

- `ProviderSettings`: model and tracing keys, shared by everything that calls a provider;
- `Settings`: the command-line tools, which need the database URL they write to or read from;
- `ServiceSettings`: the HTTP service (stage 8), which connects only through a read-only role
  and never needs the writer's URL.
"""

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from tariff_classifier.providers import VOYAGE_BASE_URL


class ProviderSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        # "OPENAI_API_KEY=" (as in .env.example) means unset, not a blank key.
        env_ignore_empty=True,
        # Validation errors would otherwise echo every input, API keys included.
        hide_input_in_errors=True,
    )

    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    # Embeddings for the search index (stage 5): build.nvidia.com, keys start with "nvapi-".
    nvidia_api_key: SecretStr | None = None
    # Second embedding model (stage 6): Voyage AI through MongoDB Atlas > AI Model APIs.
    voyage_api_key: SecretStr | None = None
    # Keys from voyageai.com use https://api.voyageai.com/v1 instead.
    voyage_base_url: str = VOYAGE_BASE_URL
    # Langfuse tracing is optional: it is on only when both keys are set.
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_base_url: str = "https://cloud.langfuse.com"


class Settings(ProviderSettings):
    # repr=False: the URL usually embeds the database password.
    database_url: str = Field(repr=False)
    # Password given to the read-only role by `ingestion create-reader` (stage 8).
    reader_db_password: SecretStr | None = None


class ServiceSettings(ProviderSettings):
    # The read-only role's URL; secret because it embeds that role's password.
    reader_database_url: SecretStr
    service_collection: str = "sections__voyage-4-large"
    api_rate_per_minute: int = Field(default=10, ge=1)
    api_daily_questions: int = Field(default=200, ge=1)


@lru_cache
def get_settings() -> Settings:
    """Settings for the running process, validated on first use (fails if something is missing)."""
    return Settings()
