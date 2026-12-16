"""Fetch the rulings the index uses, by number, from the committed manifest (reproduction).

The collector starts from seed files saved in a browser, which are not in the repository, so a
clone cannot repeat the collection. It can fetch the exact rulings the index was built from:
their numbers are in `data/manifest/rulings.csv`. Fetching numbers already published is not
enumeration (rule 8): it is the same `GET /api/ruling/{number}` the collector makes when it
follows a citation, through the same polite client (1 request per second).

CBP can edit a ruling after it is published, so each fetched ruling's metadata is compared
with the manifest and the differences are reported. The manifest itself is never rewritten.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from tariff_classifier.ingestion.corpus import index_candidates
from tariff_classifier.sources.cross import RulingStore, fetch_ruling
from tariff_classifier.sources.http import PoliteClient
from tariff_classifier.sources.manifest import METADATA_COLUMNS, metadata_fields


@dataclass
class RefetchReport:
    fetched: int = 0
    cached: int = 0
    not_found: int = 0
    differs: list[str] = field(default_factory=list)


def refetch_index_rulings(
    client: PoliteClient,
    store: RulingStore,
    rows: Sequence[Mapping[str, str]],
    excluded: frozenset[str],
    *,
    now: Callable[[], datetime],
) -> RefetchReport:
    report = RefetchReport()
    by_number = {row["ruling_number"]: row for row in rows}
    for number in index_candidates(rows, excluded):
        outcome = fetch_ruling(client, store, number, found_via="manifest", depth=0, now=now)
        if outcome == "not_found":
            report.not_found += 1
            continue
        if outcome == "fetched":
            report.fetched += 1
        else:
            report.cached += 1
        record = store.load_record(number)
        expected = by_number[number]
        if record is None or any(
            metadata_fields(record)[column] != expected.get(column, "")
            for column in METADATA_COLUMNS
        ):
            report.differs.append(number)
    return report
