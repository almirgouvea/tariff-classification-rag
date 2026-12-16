import traceback

import pytest
from pydantic import SecretStr, ValidationError

from tariff_classifier.config import ServiceSettings, Settings

DB_URL = "postgresql://user:pass@localhost:5432/customs"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "DATABASE_URL",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_BASE_URL",
        "NVIDIA_API_KEY",
        "VOYAGE_API_KEY",
        "VOYAGE_BASE_URL",
        "READER_DATABASE_URL",
        "READER_DB_PASSWORD",
        "SERVICE_COLLECTION",
        "API_RATE_PER_MINUTE",
        "API_DAILY_QUESTIONS",
    ):
        monkeypatch.delenv(name, raising=False)


def test_reads_database_url_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    assert Settings(_env_file=None).database_url == DB_URL


def test_missing_database_url_raises() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_api_keys_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    settings = Settings(_env_file=None)
    assert settings.anthropic_api_key is None
    assert settings.openai_api_key is None


def test_empty_api_key_is_treated_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    # .env.example ships "ANTHROPIC_API_KEY=" (empty); copying it must not yield a blank key.
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    assert Settings(_env_file=None).anthropic_api_key is None


def test_api_key_not_exposed_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-123")
    settings = Settings(_env_file=None)
    assert "sk-test-123" not in repr(settings)
    assert settings.anthropic_api_key is not None
    assert settings.anthropic_api_key.get_secret_value() == "sk-test-123"


def test_database_password_not_exposed_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:db-pw-xyz@localhost:5432/customs")
    settings = Settings(_env_file=None)
    assert "db-pw-xyz" not in repr(settings)
    assert settings.database_url.endswith("@localhost:5432/customs")


def test_validation_error_does_not_echo_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    # A startup failure (here: DATABASE_URL missing) must not print the other inputs.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-LEAKCHECK-987")
    with pytest.raises(ValidationError) as excinfo:
        Settings(_env_file=None)
    assert "LEAKCHECK" not in str(excinfo.value)


def test_langfuse_settings_default_to_off_and_cloud(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    settings = Settings(_env_file=None)
    assert settings.langfuse_public_key is None and settings.langfuse_secret_key is None
    assert settings.langfuse_base_url == "https://cloud.langfuse.com"


def test_nvidia_key_is_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-LEAK")
    settings = Settings(_env_file=None)
    assert settings.nvidia_api_key is not None
    assert settings.nvidia_api_key.get_secret_value() == "nvapi-LEAK"
    assert "LEAK" not in repr(settings)


READER_URL = "postgresql://classifier_reader:reader-pw-42@localhost:5432/customs"


def test_service_settings_load_without_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("READER_DATABASE_URL", READER_URL)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-x")
    settings = ServiceSettings(_env_file=None)
    assert settings.service_collection == "sections__voyage-4-large"
    assert settings.reader_database_url.get_secret_value() == READER_URL
    assert (settings.api_rate_per_minute, settings.api_daily_questions) == (10, 200)


def test_service_settings_hide_reader_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("READER_DATABASE_URL", READER_URL)
    assert "reader-pw-42" not in repr(ServiceSettings(_env_file=None))


def test_missing_reader_url_error_has_no_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
    with pytest.raises(ValidationError) as excinfo:
        ServiceSettings(_env_file=None)
    assert "sk-ant-secret" not in "".join(traceback.format_exception(excinfo.value))


def test_limits_must_be_positive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("READER_DATABASE_URL", READER_URL)
    monkeypatch.setenv("API_RATE_PER_MINUTE", "0")
    with pytest.raises(ValidationError):
        ServiceSettings(_env_file=None)


def test_voyage_base_url_defaults_to_atlas_and_can_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    assert Settings(_env_file=None).voyage_base_url == "https://ai.mongodb.com/v1"
    monkeypatch.setenv("VOYAGE_BASE_URL", "https://api.voyageai.com/v1")
    assert Settings(_env_file=None).voyage_base_url == "https://api.voyageai.com/v1"


def test_reader_db_password_is_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    monkeypatch.setenv("READER_DB_PASSWORD", "rd-pw-LEAK")
    settings = Settings(_env_file=None)
    assert "rd-pw-LEAK" not in repr(settings)
    assert settings.reader_db_password == SecretStr("rd-pw-LEAK")
