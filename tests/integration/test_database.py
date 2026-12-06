import psycopg
import pytest

from customs_classifier.db import check_health

pytestmark = pytest.mark.integration


def test_pgvector_extension_installed(database_url: str) -> None:
    assert check_health(database_url)


def test_vector_type_roundtrip(database_url: str) -> None:
    with psycopg.connect(database_url) as conn:
        row = conn.execute("SELECT '[1,2,3]'::vector").fetchone()
    assert row is not None
    assert str(row[0]) == "[1,2,3]"
