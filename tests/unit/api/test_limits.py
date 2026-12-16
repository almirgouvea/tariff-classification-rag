"""Rate limits: per client per minute, and in total per UTC day (cost abuse, stage 8)."""

import threading
from datetime import UTC, datetime, timedelta

import pytest

from tariff_classifier.api.limits import RateLimiter

START = datetime(2026, 12, 15, 23, 0, tzinfo=UTC)


class Clock:
    def __init__(self, at: datetime = START) -> None:
        self.at = at

    def __call__(self) -> datetime:
        return self.at

    def advance(self, seconds: float) -> None:
        self.at += timedelta(seconds=seconds)


def test_eleventh_request_in_a_minute_waits() -> None:
    clock = Clock()
    limiter = RateLimiter(per_minute=10, per_day=200, now=clock)
    for _ in range(10):
        assert limiter.check("a") is None
        clock.advance(1)
    wait = limiter.check("a")
    assert wait == pytest.approx(50.0)


def test_window_slides() -> None:
    clock = Clock()
    limiter = RateLimiter(per_minute=2, per_day=200, now=clock)
    assert limiter.check("a") is None
    clock.advance(30)
    assert limiter.check("a") is None
    assert limiter.check("a") is not None
    clock.advance(31)  # the first request is now more than 60 s old
    assert limiter.check("a") is None


def test_clients_are_independent() -> None:
    limiter = RateLimiter(per_minute=1, per_day=200, now=Clock())
    assert limiter.check("a") is None
    assert limiter.check("b") is None
    assert limiter.check("a") is not None


def test_daily_cap_is_global_and_resets_at_utc_midnight() -> None:
    clock = Clock()
    limiter = RateLimiter(per_minute=10, per_day=3, now=clock)
    assert [limiter.check(c) for c in ("a", "b", "c")] == [None, None, None]
    wait = limiter.check("d")
    assert wait == pytest.approx(3600.0)  # 23:00 UTC: one hour to midnight
    clock.advance(3600)
    assert limiter.check("d") is None


def test_refused_requests_are_not_counted() -> None:
    clock = Clock()
    limiter = RateLimiter(per_minute=1, per_day=2, now=clock)
    assert limiter.check("a") is None
    for _ in range(5):
        assert limiter.check("a") is not None  # refused by the minute limit
    assert limiter.check("b") is None  # the day still had room for one more


def test_concurrent_requests_never_exceed_limit() -> None:
    limiter = RateLimiter(per_minute=10, per_day=200, now=Clock())
    results: list[float | None] = []
    lock = threading.Lock()
    barrier = threading.Barrier(50)

    def call() -> None:
        barrier.wait()
        outcome = limiter.check("a")
        with lock:
            results.append(outcome)

    threads = [threading.Thread(target=call) for _ in range(50)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count(None) == 10
