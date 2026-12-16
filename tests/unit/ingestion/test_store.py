from typing import Any

from psycopg import sql as pgsql
from pydantic import SecretStr

from tariff_classifier.ingestion.store import create_reader_role, schema_sql, vector_literal


def test_vector_literal() -> None:
    assert vector_literal([0.5, -1.0, 2.25]) == "[0.5,-1,2.25]"


def test_vector_literal_keeps_float32_precision() -> None:
    assert vector_literal([0.123456789123]) == "[0.123456789]"


def test_schema_lives_in_its_own_schema_and_revokes_public_roles() -> None:
    sql = schema_sql()
    assert "CREATE SCHEMA IF NOT EXISTS rag" in sql
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql
    assert "'anon'" in sql and "'authenticated'" in sql


class RecordingPgConn:
    def encrypt_password(self, passwd: bytes, user: bytes, algorithm: bytes | None = None) -> bytes:
        assert algorithm == b"scram-sha-256"
        return b"SCRAM-SHA-256$4096:fake-verifier"


class RecordingConn:
    """Records each statement as text; answers the three lookups create_reader_role makes."""

    def __init__(self) -> None:
        self.statements: list[str] = []
        self.pgconn = RecordingPgConn()

    def execute(self, query: Any, params: Any = None) -> Any:
        text = query.as_string(None) if isinstance(query, pgsql.Composable) else query
        self.statements.append(text)
        row: tuple[Any, ...] | None = None
        if "pg_extension" in text:
            row = ("extensions",)
        elif "role_table_grants" in text:
            row = (3,)
        return type("Cursor", (), {"fetchone": lambda self: row})()


def test_reader_password_is_sent_as_a_scram_verifier() -> None:
    # Postgres logs a failing statement verbatim, and Supabase may log role DDL: never the password.
    conn = RecordingConn()
    assert create_reader_role(conn, SecretStr("plain-pw-LEAK")) == 3  # type: ignore[arg-type]
    statements = "\n".join(conn.statements)
    assert "plain-pw-LEAK" not in statements
    assert "PASSWORD 'SCRAM-SHA-256$4096:fake-verifier'" in statements
