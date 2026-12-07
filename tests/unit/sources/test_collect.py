from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from tariff_classifier.domain.models import HTSCode
from tariff_classifier.sources.collect import (
    CollectConfig,
    CollectReport,
    collect,
    exclusion_reason,
    load_seeds,
)
from tariff_classifier.sources.cross import RulingRecord, RulingStore

from .fixtures import fast_client, ruling_payload, ruling_transport

NOW = datetime(2026, 12, 6, 12, 0, 0, tzinfo=UTC)


def _now() -> datetime:
    return NOW


def _seed_dir(tmp_path: Path, *numbers: str) -> Path:
    seeds = tmp_path / "seeds"
    seeds.mkdir(exist_ok=True)
    (seeds / "seeds.txt").write_text(" ".join(numbers), encoding="utf-8")
    return seeds


def _citing(number: str, *cited: str, collection: str = "ny") -> dict[str, Any]:
    text = f"{number}\r\rTARIFF NO.: 8507.60.0020\r\r" + " ".join(f"NY {c}." for c in cited)
    return ruling_payload(number, collection=collection, text=text)


def _run(
    tmp_path: Path,
    payloads: dict[str, dict[str, Any]],
    seeds: list[str],
    calls: list[str],
    *,
    store_dir: str = "cross",
    **config: Any,
) -> tuple[CollectReport, RulingStore]:
    store = RulingStore(tmp_path / store_dir)
    cfg = CollectConfig(seeds_dir=_seed_dir(tmp_path, *seeds), **config)
    client = fast_client(ruling_transport(payloads, calls))
    return collect(client, store, cfg, now=_now), store


def test_load_seeds_sorted_and_deduped(tmp_path: Path) -> None:
    (tmp_path / "b.txt").write_text("N000002 N000001", encoding="utf-8")
    (tmp_path / "a.csv").write_text(
        "Date Modified, Ruling Number, Collection, Url\n"
        "1/1/2026,N000003,NY,https://rulings.cbp.gov/ruling/N000003\n"
        "1/1/2026,N000001,NY,https://rulings.cbp.gov/ruling/N000001\n",
        encoding="utf-8",
    )
    assert load_seeds(tmp_path) == ["N000001", "N000003", "N000002"]


def test_load_seeds_cp1252_html(tmp_path: Path) -> None:
    html = "<p>Résumé</p><a href='/ruling/N123456'>".encode("cp1252")
    (tmp_path / "x.html").write_bytes(html)
    assert load_seeds(tmp_path) == ["N123456"]


def test_load_seeds_missing_dir_is_empty(tmp_path: Path) -> None:
    assert load_seeds(tmp_path / "nope") == []


def _record(**overrides: Any) -> RulingRecord:
    fields: dict[str, Any] = {
        "ruling_number": "N300001",
        "collection": "ny",
        "ruling_date": date(2025, 3, 4),
        "tariffs": (HTSCode.parse("8507.60.0020"),),
        "tariff_source": "field",
        "n_invalid_tariffs": 0,
        "operationally_revoked": False,
        "revoked_by": (),
        "modified_by": (),
        "revokes": (),
        "modifies": (),
        "related": (),
        "cites": (),
        "found_via": "seed",
        "depth": 0,
        "fetched_at": NOW,
        "raw_sha256": "0" * 64,
    }
    fields.update(overrides)
    return RulingRecord(**fields)


@pytest.mark.parametrize(
    ("record", "reason"),
    [
        (None, "not_found"),
        (_record(collection="hq"), "collection"),
        (_record(ruling_date=date(2024, 12, 31)), "date"),
        (_record(ruling_date=None), "date"),
        (_record(tariffs=()), "no_tariff"),
        (_record(tariffs=(HTSCode.parse("9504.10.00"),)), "chapter"),
        (_record(), None),
        (_record(ruling_date=date(2025, 1, 1)), None),
    ],
)
def test_exclusion_reasons(record: RulingRecord | None, reason: str | None, tmp_path: Path) -> None:
    assert exclusion_reason(record, CollectConfig(seeds_dir=tmp_path)) == reason


def test_collect_follows_citations_of_kept_only(tmp_path: Path) -> None:
    payloads = {
        "N300001": _citing("N300001", "N300002", "H300003"),
        "N300002": _citing("N300002"),
        "H300003": _citing("H300003", "N300004", collection="hq"),
        "N300004": _citing("N300004"),
    }
    calls: list[str] = []
    report, store = _run(tmp_path, payloads, ["N300001"], calls)
    assert sorted(calls) == ["H300003", "N300001", "N300002"]
    assert report.fetched == 3
    assert store.read("N300002")["found_via"] == "cites:N300001"
    assert store.read("N300002")["depth"] == 1


def test_collect_respects_max_depth(tmp_path: Path) -> None:
    payloads = {
        "N300001": _citing("N300001", "N300002"),
        "N300002": _citing("N300002", "N300003"),
        "N300003": _citing("N300003", "N300004"),
        "N300004": _citing("N300004"),
    }
    calls: list[str] = []
    _run(tmp_path, payloads, ["N300001"], calls, max_depth=2)
    assert calls == ["N300001", "N300002", "N300003"]


def test_collect_cached_costs_no_budget_but_is_followed(tmp_path: Path) -> None:
    payloads = {"N300001": _citing("N300001", "N300002"), "N300002": _citing("N300002")}
    store = RulingStore(tmp_path / "cross")
    store.write("N300001", payloads["N300001"], fetched_at=NOW, found_via="seed", depth=0)
    calls: list[str] = []
    report, _ = _run(tmp_path, payloads, ["N300001"], calls, budget=1)
    assert calls == ["N300002"]
    assert (report.cached, report.fetched, report.attempts) == (1, 1, 1)
    assert report.budget_exhausted is False


def test_collect_counts_not_found(tmp_path: Path) -> None:
    calls: list[str] = []
    report, store = _run(tmp_path, {}, ["N300009"], calls)
    assert report.not_found == 1
    assert store.status("N300009") == "not_found"


def test_collect_budget_exhausted(tmp_path: Path) -> None:
    payloads = {n: _citing(n) for n in ("N300001", "N300002", "N300003")}
    calls: list[str] = []
    report, _ = _run(tmp_path, payloads, list(payloads), calls, budget=2)
    assert report.budget_exhausted is True
    assert calls == ["N300001", "N300002"]
    rerun, _ = _run(tmp_path, payloads, list(payloads), calls, budget=2)
    assert calls[2:] == ["N300003"]
    assert (rerun.cached, rerun.fetched, rerun.budget_exhausted) == (2, 1, False)


def test_collect_is_deterministic(tmp_path: Path) -> None:
    payloads = {
        "N300001": _citing("N300001", "N300003", "N300002"),
        "N300005": _citing("N300005", "N300002"),
        "N300002": _citing("N300002", "N300004"),
        "N300003": _citing("N300003"),
        "N300004": _citing("N300004"),
    }
    seeds = ["N300005", "N300001"]
    _, first = _run(tmp_path, payloads, seeds, [], store_dir="one")
    _, second = _run(tmp_path, payloads, seeds, [], store_dir="two")
    assert first.numbers() == second.numbers()
    assert [first.read(n)["found_via"] for n in first.numbers()] == [
        second.read(n)["found_via"] for n in second.numbers()
    ]
    assert first.read("N300002")["found_via"] == "cites:N300001"


def test_collect_skips_a_failing_ruling_and_continues(tmp_path: Path) -> None:
    payloads = {"N300001": _citing("N300001"), "N300003": _citing("N300003")}
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        number = request.url.path.rsplit("/", 1)[-1]
        calls.append(number)
        if number == "N300002":
            return httpx.Response(500)
        return httpx.Response(200, json=payloads[number])

    store = RulingStore(tmp_path / "cross")
    cfg = CollectConfig(seeds_dir=_seed_dir(tmp_path, "N300001", "N300002", "N300003"))
    report = collect(fast_client(httpx.MockTransport(handler)), store, cfg, now=_now)
    assert (report.fetched, report.failed) == (2, 1)
    assert "N300003" in calls
    assert store.status("N300002") == "absent"
