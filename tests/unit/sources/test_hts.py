import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from tariff_classifier.sources.hts import (
    BasicEditionSnapshot,
    HtsSnapshot,
    codes_valid_by_year,
    fetch_basic_edition,
    fetch_hts_chapter85,
    load_hts_codes,
    write_hts_manifest,
)
from tariff_classifier.sources.http import FetchError, PoliteClient

from .fixtures import fast_client

NOW = datetime(2026, 12, 6, 12, 0, 0, tzinfo=UTC)

RELEASES = [
    {"name": "2026HTSRev22", "status": "archived", "releaseStartDate": "10/01/2026"},
    {"name": "2026HTSRev23", "status": "current", "releaseStartDate": "11/10/2026"},
]
EXPORT_ROWS = [
    {"htsno": "8507", "description": "Electric storage batteries"},
    {"htsno": "8507.60.00", "description": "Lithium-ion"},
    {"htsno": "8507.60.00.10", "description": "Of a kind used in vehicles"},
    {"htsno": "8507.60.00.90", "description": "Other"},
]
BASIC_ROWS = [{"htsno": "8507"}, {"htsno": "8507.60.00"}, {"htsno": "9504.10.00"}]
LAST_MODIFIED = "Wed, 31 Dec 2025 19:23:07 GMT"


def _hts_client(
    *, releases: list[dict[str, Any]] = RELEASES, seen: list[httpx.Request] | None = None
) -> PoliteClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        path = request.url.path
        if path.endswith("/releaseList"):
            return httpx.Response(200, json=releases)
        if path.endswith("/exportList"):
            return httpx.Response(200, json=EXPORT_ROWS)
        if path.endswith("hts_2026_basic_edition_json.json"):
            return httpx.Response(200, json=BASIC_ROWS, headers={"Last-Modified": LAST_MODIFIED})
        return httpx.Response(404, text="Not Found")

    return fast_client(httpx.MockTransport(handler))


def test_fetch_picks_current_release_and_counts(tmp_path: Path) -> None:
    snapshot = fetch_hts_chapter85(_hts_client(), tmp_path, now=lambda: NOW)
    assert snapshot.release_name == "2026HTSRev23"
    assert snapshot.release_start_date == date(2026, 11, 10)
    assert snapshot.n_rows == 4
    assert snapshot.n_10_digit == 2
    assert snapshot.fetched_at == NOW
    assert (tmp_path / "2026HTSRev23_releases.json").is_file()
    assert (tmp_path / "2026HTSRev23_ch85.json").is_file()


def test_export_request_uses_full_upper_bound(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []
    snapshot = fetch_hts_chapter85(_hts_client(seen=seen), tmp_path, now=lambda: NOW)
    export = next(r for r in seen if r.url.path.endswith("/exportList"))
    assert export.url.params["to"] == "8549.99.99.99"
    assert export.url.params["from"] == "8501"
    assert "to=8549.99.99.99" in snapshot.export_url


def test_no_current_release_raises(tmp_path: Path) -> None:
    archived = [dict(r, status="archived") for r in RELEASES]
    with pytest.raises(FetchError):
        fetch_hts_chapter85(_hts_client(releases=archived), tmp_path, now=lambda: NOW)


def test_load_hts_codes(tmp_path: Path) -> None:
    path = tmp_path / "rows.json"
    path.write_text(json.dumps([*EXPORT_ROWS, {"htsno": "9504.10.00"}]), encoding="utf-8")
    assert load_hts_codes(path, chapter="85") == {"85076000", "8507600010", "8507600090"}


def test_fetch_basic_edition(tmp_path: Path) -> None:
    snapshot = fetch_basic_edition(_hts_client(), tmp_path, 2026, now=lambda: NOW)
    assert snapshot.year == 2026
    assert snapshot.n_rows == 3
    assert snapshot.last_modified == LAST_MODIFIED
    assert snapshot.url.endswith("/hts_2026_basic_edition_json.json")
    assert (tmp_path / "hts_2026_basic.json").is_file()


def test_basic_edition_404_raises(tmp_path: Path) -> None:
    with pytest.raises(FetchError):
        fetch_basic_edition(_hts_client(), tmp_path, 2022, now=lambda: NOW)


def test_codes_valid_by_year() -> None:
    basic = {2025: frozenset({"A"}), 2026: frozenset({"B"})}
    assert codes_valid_by_year(basic, frozenset({"C"})) == {
        2025: frozenset({"A", "B"}),
        2026: frozenset({"B", "C"}),
    }


def test_write_hts_manifest_roundtrip(tmp_path: Path) -> None:
    current = fetch_hts_chapter85(_hts_client(), tmp_path, now=lambda: NOW)
    basic_2026 = fetch_basic_edition(_hts_client(), tmp_path, 2026, now=lambda: NOW)
    basic_2025 = basic_2026.model_copy(update={"year": 2025})
    path = tmp_path / "manifest" / "hts.json"
    write_hts_manifest(current, [basic_2026, basic_2025], path)
    raw = path.read_bytes()
    assert b"\r\n" not in raw
    data = json.loads(raw)
    assert HtsSnapshot.model_validate(data["current"]) == current
    years = [BasicEditionSnapshot.model_validate(b).year for b in data["basic_editions"]]
    assert years == [2025, 2026]


@pytest.mark.parametrize(("releases", "rows"), [(None, EXPORT_ROWS), (RELEASES, [None])])
def test_malformed_hts_response_raises_before_writing(
    tmp_path: Path, releases: object, rows: object
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/releaseList"):
            return httpx.Response(200, json=releases)
        return httpx.Response(200, json=rows)

    with pytest.raises(FetchError):
        fetch_hts_chapter85(fast_client(httpx.MockTransport(handler)), tmp_path, now=lambda: NOW)
    assert list(tmp_path.iterdir()) == []
