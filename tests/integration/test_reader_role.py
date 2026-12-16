"""The read-only role the service connects with (stage 8), on the compose database."""

from collections.abc import Iterator

import psycopg
import pytest
from psycopg import conninfo
from pydantic import SecretStr

from tariff_classifier.ingestion.store import READER_ROLE, apply_schema, create_reader_role

pytestmark = pytest.mark.integration

PASSWORD = "reader-test-only"


def reader_url(admin_url: str) -> str:
    params = conninfo.conninfo_to_dict(admin_url)
    params.update(user=READER_ROLE, password=PASSWORD)
    return conninfo.make_conninfo(**{k: str(v) for k, v in params.items() if v is not None})


@pytest.fixture(scope="module")
def reader(database_url: str) -> Iterator[str]:
    with psycopg.connect(database_url, autocommit=True) as conn:
        apply_schema(conn)
        create_reader_role(conn, SecretStr(PASSWORD))
    yield reader_url(database_url)


def test_reader_can_select_chunks(reader: str) -> None:
    with psycopg.connect(reader, autocommit=True) as conn:
        assert conn.execute("SELECT count(*) FROM rag.chunks").fetchone() is not None


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO rag.collections (name) VALUES ('x')",
        "UPDATE rag.chunks SET text = 'x'",
        "DELETE FROM rag.chunks",
        "CREATE TABLE public.reader_was_here (id int)",
    ],
)
def test_reader_cannot_write(reader: str, statement: str) -> None:
    with psycopg.connect(reader, autocommit=True) as conn, pytest.raises(psycopg.Error):
        conn.execute(statement)


def test_reader_transactions_default_to_read_only(reader: str) -> None:
    with psycopg.connect(reader) as conn:
        assert conn.execute("SHOW transaction_read_only").fetchone() == ("on",)
        assert conn.execute("SHOW statement_timeout").fetchone() == ("5s",)


def test_reader_cannot_write_even_in_a_read_write_transaction(reader: str) -> None:
    # Read-only is only a default, which a session may lift; the missing privilege still holds.
    with psycopg.connect(reader) as conn:
        conn.execute("SET TRANSACTION READ WRITE")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("DELETE FROM rag.chunks")


def test_create_reader_twice_is_fine(database_url: str, reader: str) -> None:
    with psycopg.connect(database_url, autocommit=True) as conn:
        tables = create_reader_role(conn, SecretStr(PASSWORD))
    assert tables >= 3


def test_reader_search_path_reaches_vector(reader: str) -> None:
    with psycopg.connect(reader, autocommit=True) as conn:
        row = conn.execute("SELECT '[1,2]'::vector").fetchone()
    assert row is not None


def test_reader_has_statement_timeout(reader: str) -> None:
    with psycopg.connect(reader, autocommit=True) as conn:
        row = conn.execute("SHOW statement_timeout").fetchone()
    assert row is not None and row[0] == "5s"
