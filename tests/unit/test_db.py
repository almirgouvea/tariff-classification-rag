import time
import traceback

import pytest

from tariff_classifier.db import DatabaseUnhealthyError, check_health


def _full_report(exc: BaseException) -> str:
    """Everything a log would show: message plus the whole chained traceback."""
    return "".join(traceback.format_exception(exc))


def test_unreachable_database_raises_clear_error() -> None:
    start = time.monotonic()
    with pytest.raises(DatabaseUnhealthyError):
        check_health("postgresql://u:p@127.0.0.1:1/x", timeout_s=2)
    assert time.monotonic() - start < 10


def test_malformed_url_raises_clear_error() -> None:
    with pytest.raises(DatabaseUnhealthyError):
        check_health("not-a-database-url", timeout_s=2)


@pytest.mark.parametrize(
    ("url", "secret_parts"),
    [
        ("postgresql://u:s3cret-pw@127.0.0.1:1/x", ["s3cret-pw"]),
        # An unencoded "@" in the password shifts the split: libpq then reports the tail of
        # the password as part of the host name.
        ("postgresql://u:Secr@et99@127.0.0.1:1/x", ["Secr", "et99"]),
        ("password=hunter2-pw host=127.0.0.1 port=notaport", ["hunter2-pw"]),
    ],
)
def test_error_report_does_not_leak_password(url: str, secret_parts: list[str]) -> None:
    with pytest.raises(DatabaseUnhealthyError) as excinfo:
        check_health(url, timeout_s=2)
    report = _full_report(excinfo.value)
    for part in secret_parts:
        assert part not in report
