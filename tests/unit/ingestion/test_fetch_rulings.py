"""`ingestion fetch-rulings`: the indexed rulings, fetched by number from the committed manifest.

No network: CROSS is a MockTransport (rule 8 covers the real command's 1 request per second).
"""

import csv
from pathlib import Path
from typing import Any

import pytest

from tariff_classifier.ingestion.cli import main
from tariff_classifier.sources.cross import RulingStore
from tariff_classifier.sources.http import PoliteClient
from tariff_classifier.sources.manifest import MANIFEST_COLUMNS
from tests.unit.sources.fixtures import fast_client, ruling_payload, ruling_transport


def manifest_row(number: str, **overrides: str) -> dict[str, str]:
    values = dict.fromkeys(MANIFEST_COLUMNS, "")
    values.update(
        ruling_number=number,
        collection="ny",
        ruling_date="2025-03-04",
        tariffs="8507.60.0020",
        kept="true",
        operationally_revoked="false",
    )
    values.update(overrides)
    return values


ROWS = [
    manifest_row("N300001"),
    manifest_row("N300002"),
    manifest_row("N300003", kept="false"),
    manifest_row("N300004", revoked_by="N399999"),
    manifest_row("N300005"),  # excluded (dev/test)
]


@pytest.fixture
def dirs(tmp_path: Path) -> tuple[Path, Path]:
    data, evals = tmp_path / "data", tmp_path / "evals"
    (data / "manifest").mkdir(parents=True)
    evals.mkdir()
    with (data / "manifest" / "rulings.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(ROWS)
    (evals / "index_exclusions.csv").write_text(
        "ruling_number,reason\nN300005,dev\n", encoding="utf-8"
    )
    return data, evals


def run(dirs: tuple[Path, Path], payloads: dict[str, dict[str, Any]], calls: list[str]) -> int:
    data, evals = dirs

    def client() -> PoliteClient:
        return fast_client(ruling_transport(payloads, calls))

    return main(["fetch-rulings"], data_dir=data, evals_dir=evals, client_factory=client)


PAYLOADS = {n: ruling_payload(n) for n in ("N300001", "N300002")}


def test_fetch_rulings_fetches_only_candidates(
    dirs: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[str] = []
    assert run(dirs, PAYLOADS, calls) == 0
    assert calls == ["N300001", "N300002"]
    assert RulingStore(dirs[0] / "raw" / "cross").status("N300001") == "cached"
    assert "fetched 2, cached 0, not found 0, metadata differs 0" in capsys.readouterr().out


def test_cached_rulings_are_not_refetched(dirs: tuple[Path, Path]) -> None:
    run(dirs, PAYLOADS, [])
    calls: list[str] = []
    assert run(dirs, PAYLOADS, calls) == 0
    assert calls == []


def test_metadata_difference_is_reported(
    dirs: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    changed = {**PAYLOADS, "N300002": ruling_payload("N300002", tariffs="8507.80.0000")}
    assert run(dirs, changed, []) == 0
    out = capsys.readouterr().out
    assert "metadata differs 1" in out and "N300002" in out


def test_not_found_is_counted(dirs: tuple[Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
    assert run(dirs, {"N300001": PAYLOADS["N300001"]}, []) == 0
    assert "fetched 1, cached 0, not found 1" in capsys.readouterr().out


def test_manifest_files_are_untouched(dirs: tuple[Path, Path]) -> None:
    manifest = dirs[0] / "manifest" / "rulings.csv"
    before = manifest.read_bytes()
    run(dirs, PAYLOADS, [])
    assert manifest.read_bytes() == before
    assert not (dirs[0] / "manifest" / "coverage.md").exists()


def test_into_writes_elsewhere(dirs: tuple[Path, Path], tmp_path: Path) -> None:
    data, evals = dirs
    target = tmp_path / "elsewhere"

    def client() -> PoliteClient:
        return fast_client(ruling_transport(PAYLOADS))

    code = main(
        ["fetch-rulings", "--into", str(target)],
        data_dir=data,
        evals_dir=evals,
        client_factory=client,
    )
    assert code == 0
    assert RulingStore(target).status("N300001") == "cached"
    assert not (data / "raw" / "cross").exists()
