"""A polite HTTP client: generic User-Agent, a throttle on every attempt, bounded retries.

Public servers are shared infrastructure. Every attempt (retries included) waits for the
throttle interval, and transient failures back off instead of hammering the server.
"""

import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from types import TracebackType
from typing import Self

import httpx

# Generic on purpose: no personal name, email or URL leaves this machine in a request.
USER_AGENT = "tariff-classification-rag/0.1 (research; contact via GitHub repository)"

_BACKOFF_S = (1.0, 2.0, 4.0)


class FetchError(RuntimeError):
    """A request failed after every retry, or returned a status the caller cannot use."""


def _utc_now() -> datetime:
    return datetime.now(UTC)


def retry_after_seconds(value: str | None, now: datetime) -> float | None:
    """Parse a Retry-After header (integer seconds or an HTTP date). None if absent or invalid."""
    if value is None:
        return None
    value = value.strip()
    if value.isdigit():
        return float(int(value))
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - now).total_seconds())


def _is_retryable(status: int) -> bool:
    return status == 429 or status >= 500


class PoliteClient:
    """GET with a minimum interval between attempts and retries for transient failures.

    Returns 2xx and non-retryable 4xx responses (404 included) to the caller. Retries 429,
    5xx, timeouts and transport errors, waiting Retry-After when given, else 1, 2, 4 s.
    """

    def __init__(
        self,
        *,
        transport: httpx.BaseTransport | None = None,
        min_interval_s: float = 1.0,
        max_attempts: int = 3,
        timeout_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] = _utc_now,
    ) -> None:
        # The throttle runs as a request hook so that every request on the wire waits,
        # including retries and each hop of a redirect.
        self._http = httpx.Client(
            transport=transport,
            timeout=timeout_s,
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
            event_hooks={"request": [self._before_request]},
        )
        self._min_interval_s = min_interval_s
        self._max_attempts = max_attempts
        self._clock = clock
        self._sleep = sleep
        self._now = now
        self._last_attempt: float | None = None
        self.attempts = 0

    def _before_request(self, request: httpx.Request) -> None:
        self._throttle()
        self.attempts += 1

    def _throttle(self) -> None:
        if self._last_attempt is not None:
            wait = self._min_interval_s - (self._clock() - self._last_attempt)
            if wait > 0:
                self._sleep(wait)
        self._last_attempt = self._clock()

    def get(self, url: str, params: Mapping[str, str] | None = None) -> httpx.Response:
        last_problem = ""
        for attempt in range(self._max_attempts):
            wait: float | None = None
            try:
                response = self._http.get(url, params=params)
            except httpx.TransportError as exc:  # timeouts are transport errors too
                last_problem = type(exc).__name__
            else:
                if not _is_retryable(response.status_code):
                    return response
                last_problem = f"HTTP {response.status_code}"
                wait = retry_after_seconds(response.headers.get("Retry-After"), self._now())
            if attempt + 1 < self._max_attempts:
                backoff = _BACKOFF_S[min(attempt, len(_BACKOFF_S) - 1)]
                self._sleep(wait if wait is not None else backoff)
        raise FetchError(f"GET {url} failed after {self._max_attempts} attempts: {last_problem}")

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
