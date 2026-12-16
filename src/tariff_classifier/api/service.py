"""What the HTTP layer serves: the classifier over a read-only connection pool.

`load_service` opens the pool, refuses a role that can write (the service must never connect
as `postgres` or as the ingestion writer), loads the HTS table and builds the classifier once
through the composition root, so the API serves exactly the system the evaluation measures.
"""

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Protocol

import psycopg
from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig
from psycopg_pool import ConnectionPool
from pydantic import SecretStr

from tariff_classifier.api.limits import RateLimiter
from tariff_classifier.assembly import build_rag_classifier
from tariff_classifier.config import ServiceSettings
from tariff_classifier.errors import ConfigurationError
from tariff_classifier.hts_table import HtsTable
from tariff_classifier.rag.vector_rag import RagResult
from tariff_classifier.retrieval.errors import RetrievalError
from tariff_classifier.retrieval.vector import RulingReader, read_collection, ruling_reader

# psycopg_pool logs failed connection attempts with libpq's message, which can echo part of
# the URL (rule 7). Pool failures surface as PoolTimeout instead.
POOL_LOGGER: Final = logging.getLogger("psycopg.pool")
POOL_LOGGER.setLevel(logging.CRITICAL)

POOL_MIN: Final = 1
POOL_MAX: Final = 4  # the free Supabase pooler allows few connections
POOL_TIMEOUT_S: Final = 10.0
READ_ONLY_ROLE: Final = "the API needs a read-only database role (READER_DATABASE_URL)"
UNREACHABLE: Final = "cannot reach the database at READER_DATABASE_URL"


@dataclass(frozen=True)
class Service:
    answer: Callable[[str, RunnableConfig | None], RagResult]
    hts: HtsTable
    health: Callable[[], tuple[str, datetime]]  # raises when the index is unreachable
    trace_config: Callable[[str], RunnableConfig | None]  # per request id
    close: Callable[[], None]
    search: Callable[[str], list[Document]]  # the chosen search (k = 8), for the MCP server
    read_ruling: RulingReader  # every chunk of one indexed ruling, for the MCP server
    limiter: RateLimiter | None = None  # None: no limits (the evaluation through HTTP)
    # What identifies the classifier served (the run config); never sent to clients.
    config: Mapping[str, str] = field(default_factory=dict)


class Pool(Protocol):
    def connection(self) -> Any: ...

    def close(self) -> None: ...


def _read_only_session(conn: psycopg.Connection) -> None:
    conn.execute("SET default_transaction_read_only = on")


def open_reader_pool(url: SecretStr, *, wait_s: float = POOL_TIMEOUT_S) -> ConnectionPool:
    """A small pool of read-only connections, or a ConfigurationError that names no secret."""
    pool: ConnectionPool | None = None
    try:
        pool = ConnectionPool(
            url.get_secret_value(),
            min_size=POOL_MIN,
            max_size=POOL_MAX,
            timeout=POOL_TIMEOUT_S,
            kwargs={"autocommit": True, "connect_timeout": 10},
            configure=_read_only_session,
            name="reader",
            open=False,
        )
        pool.open(wait=True, timeout=wait_s)
    except Exception:
        if pool is not None:
            pool.close()
        raise ConfigurationError(UNREACHABLE) from None
    return pool


def assert_read_only(conn: psycopg.Connection) -> None:
    superuser = conn.execute("SELECT rolsuper FROM pg_roles WHERE rolname = current_user")
    row = superuser.fetchone()
    writes = conn.execute(
        "SELECT has_table_privilege('rag.chunks', 'INSERT')"
        " OR has_table_privilege('rag.chunks', 'UPDATE')"
        " OR has_table_privilege('rag.chunks', 'DELETE')"
    ).fetchone()
    if (row is not None and row[0]) or (writes is not None and writes[0]):
        raise ConfigurationError(READ_ONLY_ROLE)


def load_service(
    settings: ServiceSettings,
    data_dir: Path = Path("data"),
    *,
    open_pool: Callable[[SecretStr], Pool] = open_reader_pool,
    build: Callable[..., Any] = build_rag_classifier,
    rate_limit: bool = True,
) -> Service:
    collection = settings.service_collection
    pool = open_pool(settings.reader_database_url)
    try:
        with pool.connection() as conn:
            assert_read_only(conn)
        assembled = build(
            settings,
            connect=pool.connection,
            data_dir=data_dir,
            collection=collection,
            session_id="api-startup",
            tags=["api", collection],
        )
    except psycopg.Error as error:
        pool.close()
        raise ConfigurationError(f"database error ({type(error).__name__})") from None
    except RetrievalError as error:
        pool.close()
        raise ConfigurationError(str(error)) from None
    except BaseException:
        pool.close()
        raise

    def health() -> tuple[str, datetime]:
        with pool.connection() as conn:
            stored = read_collection(conn, collection)
        return stored.name, stored.built_at

    def trace_config(request_id: str) -> RunnableConfig | None:
        tracing = assembled.tracing
        return tracing.for_session(request_id) if tracing is not None else None

    def close() -> None:
        assembled.close()
        pool.close()

    return Service(
        answer=assembled.classifier.answer,
        hts=assembled.hts,
        health=health,
        trace_config=trace_config,
        close=close,
        search=assembled.retriever.invoke,
        read_ruling=ruling_reader(pool.connection, collection),
        limiter=RateLimiter(
            settings.api_rate_per_minute,
            settings.api_daily_questions,
            now=lambda: datetime.now(UTC),
        )
        if rate_limit
        else None,
        config=dict(assembled.config),
    )
