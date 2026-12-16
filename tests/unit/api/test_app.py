"""The HTTP layer with a fake service: requests, responses, errors and logs (rule 6)."""

import dataclasses
import logging
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from typing import Any

import anthropic
import httpx
import httpx2
import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg_pool import PoolTimeout

import tariff_classifier.api.app as app_module
from tariff_classifier.api.app import create_app
from tariff_classifier.api.service import Service
from tariff_classifier.domain.models import HTSCode
from tariff_classifier.hts_table import HtsEntry, HtsTable
from tariff_classifier.retrieval.errors import RetrievalError

from .fakes import COLLECTION, fake_service, rag_result

INVALID = {
    "error": "invalid_request",
    "detail": 'send JSON {"description": "..."} with 3 to 4000 characters',
}
DESCRIPTION = "A wireless router for home use"


def ticking(*values: float) -> Callable[[], float]:
    times = iter(values)
    return lambda: next(times)


@pytest.fixture
def client_for() -> Iterator[Callable[..., TestClient]]:
    clients: list[TestClient] = []

    def make(service: Service, clock: Callable[[], float] | None = None) -> TestClient:
        app = create_app(lambda: service, **({"clock": clock} if clock else {}))
        client = TestClient(app, raise_server_exceptions=False)
        client.__enter__()
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.__exit__(None, None, None)


def test_classify_returns_code_hts_citations_cost_latency(
    client_for: Callable[..., TestClient],
) -> None:
    client = client_for(fake_service(), clock=ticking(0.0, 1.5))
    response = client.post("/classify", json={"description": DESCRIPTION})
    assert response.status_code == 200
    body = response.json()
    assert body["code"] == "8517.62.00" and body["abstained"] is False
    assert body["abstain_reason"] is None
    assert body["hts"] == {
        "description": "Telephone sets > Machines for the reception of data",
        "general_rate": "Free",
    }
    assert body["citations"] == [
        {
            "ruling": "N300001",
            "url": "https://rulings.cbp.gov/ruling/N300001",
            "passages": ["The router forwards data packets.", "It is classified in 8517.62.00."],
        }
    ]
    assert body["cost_usd"] == pytest.approx(0.0007)
    assert body["latency_ms"] == 1500
    assert response.headers["X-Request-ID"] == body["request_id"]


def test_citation_without_stored_url_gets_the_cross_link(
    client_for: Callable[..., TestClient],
) -> None:
    service = fake_service(answer=lambda d, c: rag_result(cited=("N300002",)))
    body = client_for(service).post("/classify", json={"description": DESCRIPTION}).json()
    assert body["citations"][0]["url"] == "https://rulings.cbp.gov/ruling/N300002"


def test_abstention_is_200_with_reason(client_for: Callable[..., TestClient]) -> None:
    service = fake_service(answer=lambda d, c: rag_result(code=None, reason="out_of_scope"))
    response = client_for(service).post("/classify", json={"description": DESCRIPTION})
    body = response.json()
    assert response.status_code == 200
    assert body["code"] is None and body["abstained"] is True
    assert body["abstain_reason"] == "out_of_scope"
    assert body["hts"] is None and body["citations"] == []


def test_code_not_in_current_release_gives_null_hts(client_for: Callable[..., TestClient]) -> None:
    service = fake_service(answer=lambda d, c: rag_result(code="8517.69.99", cited=()))
    response = client_for(service).post("/classify", json={"description": DESCRIPTION})
    assert response.status_code == 200
    assert response.json()["hts"] is None


def test_request_id_reaches_the_trace_config(client_for: Callable[..., TestClient]) -> None:
    seen: list[Any] = []

    def answer(description: str, config: Any) -> Any:
        seen.append(config)
        return rag_result()

    service = fake_service(
        answer=answer, trace_config=lambda rid: {"metadata": {"langfuse_session_id": rid}}
    )
    body = client_for(service).post("/classify", json={"description": DESCRIPTION}).json()
    assert seen == [{"metadata": {"langfuse_session_id": body["request_id"]}}]


@pytest.mark.parametrize(
    "send",
    [
        {"json": {"description": "  "}},
        {"json": {"description": "ab"}},
        {"json": {"description": "x" * 4001}},
        {"json": {"description": 123}},
        {"json": {}},
        {"content": b"not json at all", "headers": {"content-type": "application/json"}},
    ],
)
def test_invalid_requests_get_one_generic_422_without_echo(
    client_for: Callable[..., TestClient], send: dict[str, Any]
) -> None:
    response = client_for(fake_service()).post("/classify", **send)
    assert response.status_code == 422
    assert response.json() == INVALID
    assert "xxxx" not in response.text and "not json" not in response.text


def test_description_of_4000_chars_after_strip_is_accepted(
    client_for: Callable[..., TestClient],
) -> None:
    seen: list[str] = []

    def answer(description: str, config: Any) -> Any:
        seen.append(description)
        return rag_result()

    text = "  " + "y" * 4000 + "  "
    response = client_for(fake_service(answer=answer)).post("/classify", json={"description": text})
    assert response.status_code == 200
    assert seen == ["y" * 4000]


def _request() -> httpx2.Request:  # the Anthropic SDK is built on httpx2
    return httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


@pytest.mark.parametrize(
    "error",
    [
        RetrievalError("collection x not found"),
        psycopg.OperationalError("server closed the connection"),
        PoolTimeout("couldn't get a connection after 10.00 sec"),
        httpx.ConnectTimeout("timed out"),
        anthropic.APIConnectionError(request=_request()),
        anthropic.APITimeoutError(request=_request()),
        anthropic.RateLimitError(
            "rate", response=httpx2.Response(429, request=_request()), body=None
        ),
        anthropic.InternalServerError(
            "boom", response=httpx2.Response(529, request=_request()), body=None
        ),
    ],
)
def test_unavailable_errors_give_503(
    client_for: Callable[..., TestClient], error: Exception
) -> None:
    def answer(description: str, config: Any) -> Any:
        raise error

    response = client_for(fake_service(answer=answer)).post(
        "/classify", json={"description": DESCRIPTION}
    )
    assert response.status_code == 503
    assert response.json() == {"error": "unavailable"}


def test_unexpected_error_gives_500_with_request_id(
    client_for: Callable[..., TestClient],
) -> None:
    def answer(description: str, config: Any) -> Any:
        raise ValueError("internal detail postgres:pw-in-msg@host")

    response = client_for(fake_service(answer=answer)).post(
        "/classify", json={"description": DESCRIPTION}
    )
    body = response.json()
    assert response.status_code == 500
    assert body == {"error": "internal_error", "request_id": response.headers["X-Request-ID"]}
    assert "pw-in-msg" not in response.text


def test_log_line_has_no_description_text(
    client_for: Callable[..., TestClient], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="tariff_classifier.api")
    client_for(fake_service()).post("/classify", json={"description": DESCRIPTION})
    [line] = [r.getMessage() for r in caplog.records if r.name == "tariff_classifier.api"]
    assert "status=200" in line and "outcome=8517.62.00" in line
    assert f"description_chars={len(DESCRIPTION)}" in line
    assert "wireless router" not in line


def test_error_log_has_class_only(
    client_for: Callable[..., TestClient], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)

    def answer(description: str, config: Any) -> Any:
        raise psycopg.OperationalError("connection to postgres:pw-in-msg@host failed")

    client_for(fake_service(answer=answer)).post("/classify", json={"description": DESCRIPTION})
    text = "\n".join(r.getMessage() for r in caplog.records) + caplog.text
    assert "error=OperationalError" in text
    assert "pw-in-msg" not in text


def test_health_ok(client_for: Callable[..., TestClient]) -> None:
    response = client_for(fake_service()).get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "collection": COLLECTION,
        "built_at": "2026-12-15T10:00:00Z",
    }


def test_health_unavailable(client_for: Callable[..., TestClient]) -> None:
    def broken() -> Any:
        raise psycopg.OperationalError("postgres:pw-in-msg@host")

    response = client_for(fake_service(health=broken)).get("/health")
    assert response.status_code == 503
    assert response.json() == {"status": "unavailable"}


class BrokenTable(HtsTable):
    def entry(self, code: HTSCode) -> HtsEntry | None:
        raise KeyError("detail postgres:pw-in-msg@host")


def test_error_after_the_answer_is_a_generic_500(client_for: Callable[..., TestClient]) -> None:
    service = dataclasses.replace(fake_service(), hts=BrokenTable(codes=frozenset(), sha256="x"))
    response = client_for(service).post("/classify", json={"description": DESCRIPTION})
    assert response.status_code == 500
    request_id = response.headers["X-Request-ID"]
    assert response.json() == {"error": "internal_error", "request_id": request_id}
    assert "pw-in-msg" not in response.text


def test_unexpected_errors_never_escape_the_app(caplog: pytest.LogCaptureFixture) -> None:
    # An exception that leaves the app is logged by the server with its message and traceback.
    service = dataclasses.replace(fake_service(), hts=BrokenTable(codes=frozenset(), sha256="x"))
    caplog.set_level(logging.DEBUG)
    with TestClient(create_app(lambda: service)) as client:  # re-raises server exceptions
        response = client.post("/classify", json={"description": DESCRIPTION})
    assert response.status_code == 500
    assert "pw-in-msg" not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


def test_classify_returns_429_with_retry_after(client_for: Callable[..., TestClient]) -> None:
    from tariff_classifier.api.limits import RateLimiter

    limiter = RateLimiter(per_minute=1, per_day=200, now=lambda: datetime(2026, 12, 15, tzinfo=UTC))
    client = client_for(dataclasses.replace(fake_service(), limiter=limiter))
    assert client.post("/classify", json={"description": DESCRIPTION}).status_code == 200
    refused = client.post("/classify", json={"description": DESCRIPTION})
    assert refused.status_code == 429
    assert refused.json() == {"error": "rate_limited"}
    assert refused.headers["Retry-After"] == "60"


def test_health_is_not_rate_limited(client_for: Callable[..., TestClient]) -> None:
    from tariff_classifier.api.limits import RateLimiter

    limiter = RateLimiter(per_minute=1, per_day=1, now=lambda: datetime(2026, 12, 15, tzinfo=UTC))
    client = client_for(dataclasses.replace(fake_service(), limiter=limiter))
    assert [client.get("/health").status_code for _ in range(3)] == [200, 200, 200]


def test_service_logs_reach_the_console_under_uvicorn(monkeypatch: pytest.MonkeyPatch) -> None:
    # uvicorn configures only its own loggers: without this, the per-request lines are dropped.
    logger = logging.getLogger("tariff_classifier.api")
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setattr(logger, "level", logging.NOTSET)
    app_module.configure_logging()
    app_module.configure_logging()
    assert logger.getEffectiveLevel() == logging.INFO
    assert len(logger.handlers) == 1
