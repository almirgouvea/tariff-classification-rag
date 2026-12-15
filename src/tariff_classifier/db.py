"""Database connectivity and health."""

import math
from collections.abc import Sequence

import psycopg


def vector_literal(values: Sequence[float]) -> str:
    """pgvector's text form. Nine significant digits round-trip a float32 exactly."""
    return "[" + ",".join(format(value, ".9g") for value in values) + "]"


class DatabaseUnhealthyError(RuntimeError):
    """The database is unreachable, misconfigured, or missing the pgvector extension."""


class ExtensionMissingError(DatabaseUnhealthyError):
    """Connected, but the pgvector extension is not enabled in this database."""


def check_health(database_url: str, timeout_s: float = 3.0) -> str:
    """Connect, confirm pgvector is installed, and return its version.

    Raises DatabaseUnhealthyError. Connection errors are reported without libpq's message and
    without exception chaining, because libpq echoes parts of the URL (with an unencoded "@" in
    the password, part of the password shows up as the host name). Debug connectivity with
    `docker compose ps` / `psql` instead.
    """
    # libpq takes whole seconds and treats anything below 2 as 2.
    connect_timeout = max(2, math.ceil(timeout_s))
    try:
        conn = psycopg.connect(database_url, connect_timeout=connect_timeout)
    except psycopg.OperationalError:
        raise DatabaseUnhealthyError(
            "cannot connect to the database: check that it is running "
            "(docker compose up -d --wait) and that DATABASE_URL is correct"
        ) from None
    except psycopg.Error:
        raise DatabaseUnhealthyError("DATABASE_URL is not a valid connection string") from None

    with conn:
        try:
            row = conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
        except psycopg.Error as exc:
            # Connected already: query errors carry no connection string, so keep the detail.
            raise DatabaseUnhealthyError(f"health query failed: {exc}") from exc

    if row is None:
        raise ExtensionMissingError("pgvector extension not installed")
    version: str = row[0]
    return version
