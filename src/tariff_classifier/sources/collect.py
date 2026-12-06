"""Collector: seed IDs from files saved in the browser, then follow citations breadth-first.

CROSS search is behind reCAPTCHA, so discovery never enumerates numbers or calls search.
It starts from IDs the author saved from the website and follows the links that kept
rulings make to other rulings (citations and revoke/modify relations). Citations of
excluded rulings are not followed, so the crawl stays inside the chapter and date range.
"""

import heapq
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from tariff_classifier.sources.cross import RulingRecord, RulingStore, fetch_ruling
from tariff_classifier.sources.http import FetchError, PoliteClient
from tariff_classifier.sources.ruling_ids import extract_seed_ids


@dataclass(frozen=True)
class CollectConfig:
    seeds_dir: Path
    budget: int = 400
    max_depth: int = 2
    min_date: date = date(2025, 1, 1)
    collection: str = "ny"
    chapter: str = "85"


@dataclass
class CollectReport:
    seeds: int = 0
    fetched: int = 0
    cached: int = 0
    not_found: int = 0
    failed: int = 0
    attempts: int = 0
    budget_exhausted: bool = False


def load_seeds(seeds_dir: Path) -> list[str]:
    """Ruling IDs from every file in `seeds_dir`, deduplicated, in a reproducible order.

    Files are read as bytes and decoded as UTF-8 with replacement: a page saved by the
    browser may be in another encoding, and the IDs are ASCII either way.
    """
    if not seeds_dir.is_dir():
        return []
    ordered: dict[str, None] = {}
    for path in sorted(p for p in seeds_dir.iterdir() if p.is_file()):
        text = path.read_bytes().decode("utf-8", errors="replace")
        for number in sorted(extract_seed_ids(text, csv=path.suffix.lower() == ".csv")):
            ordered.setdefault(number, None)
    return list(ordered)


def exclusion_reason(record: RulingRecord | None, config: CollectConfig) -> str | None:
    """Why a ruling is left out of the corpus, or None if it is kept. First reason wins."""
    if record is None:
        return "not_found"
    if record.collection != config.collection:
        return "collection"
    if record.ruling_date is None or record.ruling_date < config.min_date:
        return "date"
    if not record.tariffs:
        return "no_tariff"
    if not any(code.digits.startswith(config.chapter) for code in record.tariffs):
        return "chapter"
    return None


def _linked(record: RulingRecord) -> set[str]:
    return set(
        record.cites
        + record.related
        + record.revoked_by
        + record.modified_by
        + record.revokes
        + record.modifies
    )


def collect(
    client: PoliteClient,
    store: RulingStore,
    config: CollectConfig,
    *,
    now: Callable[[], datetime],
) -> CollectReport:
    """Fetch seeds and the rulings kept rulings link to, up to `max_depth` and `budget`.

    The queue is ordered by (depth, number), so the same seeds and responses always give
    the same files. Cached rulings are processed too (their links are followed) without
    spending budget, which makes an interrupted or budget-limited run resumable. A ruling
    that fails after every retry is counted, left uncached and retried by the next run; it
    does not stop the crawl. `found_via` and `depth` keep the values of the first run that
    cached a ruling.
    """
    seeds = load_seeds(config.seeds_dir)
    report = CollectReport(seeds=len(seeds))
    queue: list[tuple[int, str, str]] = [(0, number, "seed") for number in seeds]
    heapq.heapify(queue)
    seen = set(seeds)

    while queue:
        depth, number, found_via = heapq.heappop(queue)
        if store.status(number) == "absent" and client.attempts >= config.budget:
            report.budget_exhausted = True
            break
        try:
            outcome = fetch_ruling(client, store, number, found_via=found_via, depth=depth, now=now)
        except FetchError:
            report.failed += 1
            continue
        if outcome == "fetched":
            report.fetched += 1
        elif outcome == "cached":
            report.cached += 1
        else:
            report.not_found += 1
            continue

        record = store.load_record(number)
        kept = record is not None and exclusion_reason(record, config) is None
        if record is None or not kept or depth >= config.max_depth:
            continue
        for linked in sorted(_linked(record) - seen):
            seen.add(linked)
            heapq.heappush(queue, (depth + 1, linked, f"cites:{number}"))

    report.attempts = client.attempts
    return report
