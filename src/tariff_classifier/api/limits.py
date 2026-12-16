"""In-memory rate limits for /classify: per client per minute, and in total per UTC day.

Every question costs money, so the service caps both how fast one client can ask and how
many questions it answers in a day across all clients. The state lives in this process: fine
for a single local server; a deployment with several workers would need a shared store.
"""

import math
import threading
from collections import deque
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta

WINDOW_S = 60.0


class RateLimiter:
    def __init__(self, per_minute: int, per_day: int, now: Callable[[], datetime]) -> None:
        self.per_minute = per_minute
        self.per_day = per_day
        self._now = now
        self._lock = threading.Lock()
        self._recent: dict[str, deque[float]] = {}
        self._day: date | None = None
        self._today = 0

    def check(self, client: str) -> float | None:
        """None if the request may go ahead (and it is counted), else the seconds to wait."""
        with self._lock:
            now = self._now().astimezone(UTC)
            stamp = now.timestamp()
            if now.date() != self._day:
                self._day, self._today = now.date(), 0
            recent = self._recent.setdefault(client, deque())
            while recent and stamp - recent[0] >= WINDOW_S:
                recent.popleft()
            if len(recent) >= self.per_minute:
                return WINDOW_S - (stamp - recent[0])
            if self._today >= self.per_day:
                midnight = datetime.combine(
                    now.date() + timedelta(days=1), datetime.min.time(), UTC
                )
                return (midnight - now).total_seconds()
            recent.append(stamp)
            self._today += 1
            return None


def retry_after_header(wait_s: float) -> str:
    return str(max(1, math.ceil(wait_s)))
