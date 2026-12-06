"""Configuration read from environment variables (and a local, uncommitted .env file)."""

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # env_ignore_empty: "OPENAI_API_KEY=" (as in .env.example) means unset, not a blank key.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    database_url: str
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None


@lru_cache
def get_settings() -> Settings:
    """Settings for the running process, validated once (fails fast if something is missing)."""
    return Settings()
