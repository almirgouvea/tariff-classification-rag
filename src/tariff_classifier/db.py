"""Database connectivity and health."""

import math

import psycopg


class DatabaseUnhealthyError(RuntimeError):
    """The database is unreachable, misconfigured, or missing the pgvector extension."""


def check_health(database_url: str, timeout_s: float = 3.0) -> str:
    """Connect, confirm pgvector is installed, and return its version.

    Raises DatabaseUnhealthyError with a message that never contains the URL (it may hold a
    password).
    """
    # libpq takes whole seconds and treats anything below 2 as 2.
    connect_timeout = max(2, math.ceil(timeout_s))
    try:
        with psycopg.connect(database_url, connect_timeout=connect_timeout) as conn:
            row = conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
    except psycopg.OperationalError as exc:
        # libpq connection errors name host and port, never the password.
        raise DatabaseUnhealthyError(f"cannot connect to database: {exc}") from exc
    except psycopg.Error:
        # Parse errors can echo the URL back, so the original message is dropped.
        raise DatabaseUnhealthyError("invalid database URL") from None

    if row is None:
        raise DatabaseUnhealthyError("pgvector extension not installed")
    version: str = row[0]
    return version
