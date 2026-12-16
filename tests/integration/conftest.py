import json
import os
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import psycopg
import pytest
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from tariff_classifier.db import DatabaseUnhealthyError, check_health
from tariff_classifier.ingestion.store import (
    CollectionInfo,
    apply_schema,
    create_reader_role,
    rebuild_collection,
)
from tests.integration.service_setup import COLLECTION, DIMS, DOCS, PASSWORD, reader_url
from tests.unit.ingestion.fakes import HashEmbedding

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


@pytest.fixture(scope="module")
def reader(database_url: str) -> Iterator[str]:
    with psycopg.connect(database_url, autocommit=True) as conn:
        apply_schema(conn)
        texts = [c.text for d in DOCS for c in d.chunks]
        info = CollectionInfo(
            name=COLLECTION,
            chunking="sections",
            embedding_model="voyage-4-large",
            dimensions=DIMS,
            built_at=datetime(2026, 12, 15, tzinfo=UTC),
            inputs_sha256="0" * 64,
        )
        rebuild_collection(
            conn, info, DOCS, HashEmbedding(DIMS).embed_documents(texts), frozenset()
        )
        create_reader_role(conn, SecretStr(PASSWORD))
    yield reader_url(database_url)


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "raw" / "hts"
    folder.mkdir(parents=True)
    rows = [
        {"htsno": "8504", "indent": "0", "description": "Electrical transformers", "general": ""},
        {"htsno": "8504.40.95", "indent": "1", "description": "Other", "general": "Free"},
    ]
    (folder / "2026HTSRev23_ch85.json").write_text(json.dumps(rows), encoding="utf-8")
    return tmp_path
