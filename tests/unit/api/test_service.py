"""Starting the service: the read-only check, the pool and secrets in errors (rules 7 and 8)."""

import logging
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from langchain_core.documents import Document
from pydantic import SecretStr

from tariff_classifier.api import service as service_module
from tariff_classifier.api.service import assert_read_only, load_service, open_reader_pool
from tariff_classifier.config import ServiceSettings
from tariff_classifier.errors import ConfigurationError

from .fakes import BUILT, COLLECTION, rag_result, table

READER_URL = "postgresql://classifier_reader:reader-pw-9@localhost:1/customs"


class FakeConn:
    def __init__(self, superuser: bool = False, writes: bool = False) -> None:
        self.answers = {"rolsuper": superuser, "has_table_privilege": writes}
        self.row: tuple[Any, ...] | None = None
        self.params: Any = None

    def execute(self, query: str, params: Any = None) -> "FakeConn":
        self.params = params
        if "rolsuper" in query:
            self.row = (self.answers["rolsuper"],)
        elif "has_table_privilege" in query:
            self.row = (self.answers["has_table_privilege"],)
        else:  # read_collection
            self.row = (COLLECTION, "sections", "voyage-4-large", 2048, BUILT, "a" * 64)
        return self

    def fetchone(self) -> tuple[Any, ...] | None:
        return self.row

    def fetchall(self) -> list[tuple[Any, ...]]:
        return []


class FakePool:
    def __init__(self, conn: FakeConn) -> None:
        self.conn = conn
        self.closed = False

    @contextmanager
    def connection(self) -> Iterator[FakeConn]:
        yield self.conn

    def close(self) -> None:
        self.closed = True


class Assembled:
    def __init__(self) -> None:
        self.closed = False
        self.hts = table()
        self.tracing = None
        self.config = {"collection": COLLECTION, "k": "8"}

        class Classifier:
            def answer(self, description: str, config: Any = None) -> Any:
                return rag_result()

        self.classifier = Classifier()

        class Retriever:
            def invoke(self, query: str) -> list[Document]:
                return [Document(page_content=f"passage for {query}")]

        self.retriever = Retriever()

    def close(self) -> None:
        self.closed = True


def settings() -> ServiceSettings:
    return ServiceSettings(
        _env_file=None,
        reader_database_url=SecretStr(READER_URL),
        anthropic_api_key=SecretStr("sk-ant-LEAK"),
    )


@pytest.mark.parametrize(("superuser", "writes"), [(True, False), (False, True)])
def test_assert_read_only_refuses_superuser_and_writer(superuser: bool, writes: bool) -> None:
    with pytest.raises(ConfigurationError, match="needs a read-only database role"):
        assert_read_only(FakeConn(superuser=superuser, writes=writes))  # type: ignore[arg-type]


def test_assert_read_only_accepts_reader() -> None:
    assert_read_only(FakeConn())  # type: ignore[arg-type]


def test_load_service_wires_answer_health_and_close(tmp_path: Path) -> None:
    pool = FakePool(FakeConn())
    assembled = Assembled()
    seen: dict[str, Any] = {}

    def build(settings: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        return assembled

    service = load_service(settings(), tmp_path, open_pool=lambda url: pool, build=build)
    assert seen["collection"] == COLLECTION and seen["data_dir"] == tmp_path
    assert seen["tags"] == ["api", COLLECTION]
    assert service.answer("a router", None).classification.code is not None
    assert service.health() == (COLLECTION, BUILT)
    assert service.trace_config("r1") is None
    assert service.config == {"collection": COLLECTION, "k": "8"}
    service.close()
    assert pool.closed and assembled.closed


def test_writer_role_closes_the_pool(tmp_path: Path) -> None:
    pool = FakePool(FakeConn(writes=True))
    with pytest.raises(ConfigurationError):
        load_service(settings(), tmp_path, open_pool=lambda url: pool, build=lambda *a, **k: None)
    assert pool.closed


def test_unreachable_pool_fails_startup_without_secret(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    with pytest.raises(ConfigurationError) as excinfo:
        open_reader_pool(SecretStr(READER_URL), wait_s=0.5)
    assert str(excinfo.value) == "cannot reach the database at READER_DATABASE_URL"
    text = "".join(traceback.format_exception(excinfo.value)) + caplog.text
    assert "reader-pw-9" not in text


def test_psycopg_pool_logger_is_silenced() -> None:
    assert service_module.POOL_LOGGER.getEffectiveLevel() >= logging.CRITICAL


def test_load_service_builds_the_limiter_from_settings(tmp_path: Path) -> None:
    pool = FakePool(FakeConn())
    s = settings().model_copy(update={"api_rate_per_minute": 2, "api_daily_questions": 5})
    service = load_service(
        s, tmp_path, open_pool=lambda url: pool, build=lambda *a, **k: Assembled()
    )
    assert service.limiter is not None
    assert (service.limiter.per_minute, service.limiter.per_day) == (2, 5)
    unlimited = load_service(
        s, tmp_path, open_pool=lambda url: pool, build=lambda *a, **k: Assembled(), rate_limit=False
    )
    assert unlimited.limiter is None


def test_load_service_exposes_search_and_ruling_reader(tmp_path: Path) -> None:
    conn = FakeConn()
    service = load_service(
        settings(),
        tmp_path,
        open_pool=lambda url: FakePool(conn),
        build=lambda *a, **k: Assembled(),
    )
    assert [d.page_content for d in service.search("a kettle")] == ["passage for a kettle"]
    assert service.read_ruling("N300001") == []
    assert conn.params == (COLLECTION, "N300001")
