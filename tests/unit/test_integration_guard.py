import traceback

import pytest

from tests.integration.conftest import safe_test_url


def test_guard_accepts_local_urls() -> None:
    url = "postgresql://postgres:x@localhost:5432/customs"
    assert safe_test_url(url) == url


@pytest.mark.parametrize("host", ["aws-0-sa-east-1.pooler.supabase.com", "db.abc.supabase.co"])
def test_guard_refuses_supabase_hosts(host: str) -> None:
    secret = "LEAK" + "PASS"  # built, so the traceback's own source line cannot contain it
    with pytest.raises(ValueError) as excinfo:
        safe_test_url(f"postgresql://postgres.abc:{secret}@{host}:5432/postgres")
    assert secret not in "".join(traceback.format_exception(excinfo.value))


def test_guard_refuses_supabase_in_keyword_form() -> None:
    with pytest.raises(ValueError):
        safe_test_url("host=db.abc.supabase.co user=postgres password=LEAKPASS dbname=postgres")
