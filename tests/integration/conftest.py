import os

import pytest
from pydantic import ValidationError

from customs_classifier.config import get_settings
from customs_classifier.db import DatabaseUnhealthyError, check_health


@pytest.fixture(scope="session")
def database_url() -> str:
    """URL of a healthy database, or skip locally / fail in CI (GitHub sets CI=true)."""
    try:
        url = get_settings().database_url
        check_health(url)
    except (DatabaseUnhealthyError, ValidationError) as exc:
        if os.environ.get("CI"):
            pytest.fail(f"Database not available in CI: {exc}")
        pytest.skip("Database not reachable; run docker compose up -d --wait")
    return url
