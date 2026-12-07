import csv
import json
from pathlib import Path

import httpx
import pytest

from tariff_classifier.sources.cli import main
from tariff_classifier.sources.http import PoliteClient

from .fixtures import RULING_PATH_PREFIX, fast_client, ruling_payload

RELEASES = [{"name": "2026HTSRev23", "status": "current", "releaseStartDate": "11/10/2026"}]
EXPORT_ROWS = [{"htsno": "8507"}, {"htsno": "8507.60.00"}, {"htsno": "8507.60.00.20"}]
RULINGS = {
    "N300001": ruling_payload("N300001", text="N300001\rSee NY N300002."),
    "N300002": ruling_payload("N300002"),
}


def _handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path.endswith("/releaseList"):
        return httpx.Response(200, json=RELEASES)
    if path.endswith("/exportList"):
        return httpx.Response(200, json=EXPORT_ROWS)
    if path.endswith("_basic_edition_json.json"):
        return httpx.Response(200, json=EXPORT_ROWS)
    number = path.removeprefix(RULING_PATH_PREFIX)
    if number in RULINGS:
        return httpx.Response(200, json=RULINGS[number])
    return httpx.Response(404, text="Not Found")


def _factory() -> PoliteClient:
    return fast_client(httpx.MockTransport(_handler))


def _no_client() -> PoliteClient:
    raise AssertionError("this command must not create an HTTP client")


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    seeds = tmp_path / "data" / "raw" / "cross_search"
    seeds.mkdir(parents=True)
    (seeds / "s.csv").write_text(
        "Date Modified, Ruling Number, Collection, Url\n"
        "1/1/2026,N300001,NY,https://rulings.cbp.gov/ruling/N300001\n",
        encoding="utf-8",
    )
    return tmp_path / "data"


def test_collect_requires_hts(data_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["collect-rulings"], client_factory=_no_client, data_dir=data_dir) == 2
    assert "run fetch-hts first" in capsys.readouterr().err


def test_coverage_requires_hts(data_dir: Path) -> None:
    assert main(["coverage"], client_factory=_no_client, data_dir=data_dir) == 2


def test_end_to_end_with_mock(data_dir: Path) -> None:
    assert main(["fetch-hts"], client_factory=_factory, data_dir=data_dir) == 0
    hts = json.loads((data_dir / "manifest" / "hts.json").read_text(encoding="utf-8"))
    assert hts["current"]["release_name"] == "2026HTSRev23"
    assert [b["year"] for b in hts["basic_editions"]] == [2025, 2026]

    assert main(["collect-rulings"], client_factory=_factory, data_dir=data_dir) == 0
    with (data_dir / "manifest" / "rulings.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["ruling_number"] for r in rows] == ["N300001", "N300002"]
    assert rows[1]["found_via"] == "cites:N300001"
    assert rows[0]["codes_in_hts_ruling_year"] == "all"
    assert "8507" in (data_dir / "manifest" / "coverage.md").read_text(encoding="utf-8")


def test_collect_budget_flag(data_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["fetch-hts"], client_factory=_factory, data_dir=data_dir)
    code = main(["collect-rulings", "--budget", "0"], client_factory=_factory, data_dir=data_dir)
    assert code == 0
    assert "rerun" in capsys.readouterr().out


def test_coverage_command_makes_no_requests(data_dir: Path) -> None:
    main(["fetch-hts"], client_factory=_factory, data_dir=data_dir)
    main(["collect-rulings"], client_factory=_factory, data_dir=data_dir)
    coverage = data_dir / "manifest" / "coverage.md"
    coverage.unlink()
    assert main(["coverage"], client_factory=_no_client, data_dir=data_dir) == 0
    assert coverage.is_file()


def test_failed_ruling_exits_1_but_writes_manifest(
    data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["fetch-hts"], client_factory=_factory, data_dir=data_dir)

    def failing() -> PoliteClient:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500)

        return fast_client(httpx.MockTransport(handler))

    assert main(["collect-rulings"], client_factory=failing, data_dir=data_dir) == 1
    assert "rerun" in capsys.readouterr().out
    assert (data_dir / "manifest" / "rulings.csv").is_file()
    assert (data_dir / "manifest" / "coverage.md").is_file()
