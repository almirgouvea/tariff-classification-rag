import os
from urllib.parse import urlsplit

import psycopg
import pytest
from pydantic_settings import BaseSettings, SettingsConfigDict

from tariff_classifier.db import DatabaseUnhealthyError, check_health

# The real index lives in Supabase; integration tests create, rebuild and drop data, so they
# must never run against it, whatever .env says.
_REMOTE_SUFFIXES = ("supabase.com", "supabase.co")


class _TestSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    test_database_url: str | None = None


def _host(url: str) -> str:
    try:
        host = psycopg.conninfo.conninfo_to_dict(url).get("host")
    except psycopg.ProgrammingError:
        host = urlsplit(url).hostname
    return str(host or "").lower()


def safe_test_url(url: str) -> str:
    """The URL, unless it points at a Supabase host. The error never repeats the URL."""
    if _host(url).endswith(_REMOTE_SUFFIXES):
        raise ValueError(
            "TEST_DATABASE_URL points at a Supabase host; integration tests only run against "
            "a local or CI database"
        ) from None
    return url


@pytest.fixture(scope="session")
def database_url() -> str:
    """URL of a healthy test database, or skip locally / fail in CI (GitHub sets CI=true)."""
    url = _TestSettings().test_database_url
    if url is None:
        if os.environ.get("CI"):
            pytest.fail("TEST_DATABASE_URL is not set in CI")
        pytest.skip("TEST_DATABASE_URL not set; integration tests need a local Postgres")
    url = safe_test_url(url)
    try:
        check_health(url)
    except DatabaseUnhealthyError as exc:
        if os.environ.get("CI"):
            pytest.fail(f"Database not available in CI: {exc}")
        pytest.skip("Database at TEST_DATABASE_URL not reachable; run docker compose up -d --wait")
    return url
