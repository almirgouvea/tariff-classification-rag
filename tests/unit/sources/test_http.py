from collections.abc import Callable, Iterator
from datetime import UTC, datetime

import httpx
import pytest

from tariff_classifier.sources.http import (
    USER_AGENT,
    FetchError,
    PoliteClient,
    retry_after_seconds,
)

NOW = datetime(2026, 12, 6, 12, 0, 0, tzinfo=UTC)
URL = "https://example.test/item"


class FakeTime:
    """A clock that only moves when the code under test sleeps."""

    def __init__(self) -> None:
        self.t = 1000.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds


def _client(handler: Callable[[httpx.Request], httpx.Response], fake: FakeTime) -> PoliteClient:
    return PoliteClient(
        transport=httpx.MockTransport(handler),
        clock=fake.clock,
        sleep=fake.sleep,
        now=lambda: NOW,
    )


def _sequence(*steps: int | Exception) -> Callable[[httpx.Request], httpx.Response]:
    """Handler that returns the given statuses (or raises the given errors) in order."""
    it: Iterator[int | Exception] = iter(steps)

    def handler(request: httpx.Request) -> httpx.Response:
        step = next(it)
        if isinstance(step, Exception):
            raise step
        return httpx.Response(step)

    return handler


def test_sends_generic_user_agent() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["user-agent"])
        return httpx.Response(200)

    with _client(handler, FakeTime()) as client:
        client.get(URL)
    assert seen == [USER_AGENT]
    assert "@" not in USER_AGENT


def test_throttles_between_attempts() -> None:
    fake = FakeTime()
    with _client(_sequence(200, 200), fake) as client:
        client.get(URL)
        client.get(URL)
    assert fake.sleeps == [1.0]


def test_retries_503_then_succeeds() -> None:
    fake = FakeTime()
    with _client(_sequence(503, 200), fake) as client:
        response = client.get(URL)
        assert response.status_code == 200
        assert client.attempts == 2


def test_honors_retry_after_seconds() -> None:
    fake = FakeTime()
    steps = iter([httpx.Response(429, headers={"Retry-After": "7"}), httpx.Response(200)])
    with _client(lambda request: next(steps), fake) as client:
        assert client.get(URL).status_code == 200
    assert 7.0 in fake.sleeps


def test_retry_after_http_date() -> None:
    now = datetime(2026, 10, 21, 7, 28, 0, tzinfo=UTC)
    assert retry_after_seconds("Wed, 21 Oct 2026 07:28:10 GMT", now=now) == 10.0
    assert retry_after_seconds("garbage", now) is None
    assert retry_after_seconds(None, now) is None


def test_does_not_retry_404() -> None:
    with _client(_sequence(404), FakeTime()) as client:
        assert client.get(URL).status_code == 404
        assert client.attempts == 1


def test_retries_timeout() -> None:
    with _client(_sequence(httpx.ConnectTimeout("slow"), 200), FakeTime()) as client:
        assert client.get(URL).status_code == 200
        assert client.attempts == 2


def test_gives_up_after_max_attempts() -> None:
    with _client(_sequence(503, 503, 503), FakeTime()) as client:
        with pytest.raises(FetchError):
            client.get(URL)
        assert client.attempts == 3


def test_redirect_hops_are_throttled_and_counted() -> None:
    fake = FakeTime()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/item":
            return httpx.Response(302, headers={"Location": "https://example.test/moved"})
        return httpx.Response(200)

    with _client(handler, fake) as client:
        assert client.get(URL).status_code == 200
        assert client.attempts == 2
    assert fake.sleeps == [1.0]
