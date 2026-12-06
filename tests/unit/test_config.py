import pytest
from pydantic import ValidationError

from customs_classifier.config import Settings

DB_URL = "postgresql://user:pass@localhost:5432/customs"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("DATABASE_URL", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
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
