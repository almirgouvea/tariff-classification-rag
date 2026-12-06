import time

import pytest

from customs_classifier.db import DatabaseUnhealthyError, check_health


def test_unreachable_database_raises_clear_error() -> None:
    start = time.monotonic()
    with pytest.raises(DatabaseUnhealthyError):
        check_health("postgresql://u:p@127.0.0.1:1/x", timeout_s=2)
    assert time.monotonic() - start < 10


def test_malformed_url_raises_clear_error() -> None:
    with pytest.raises(DatabaseUnhealthyError):
        check_health("not-a-database-url", timeout_s=2)


def test_error_message_does_not_leak_password() -> None:
    with pytest.raises(DatabaseUnhealthyError) as excinfo:
        check_health("postgresql://u:s3cret-pw@127.0.0.1:1/x", timeout_s=2)
    assert "s3cret-pw" not in str(excinfo.value)
