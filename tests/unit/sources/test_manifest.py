import csv
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from tariff_classifier.sources.collect import CollectConfig
from tariff_classifier.sources.cross import RulingStore
from tariff_classifier.sources.manifest import (
    MANIFEST_COLUMNS,
    build_rows,
    coverage_markdown,
    write_rulings_csv,
)

from .fixtures import ruling_payload

NOW = datetime(2026, 12, 6, 12, 0, 0, tzinfo=UTC)


@pytest.fixture
def store(tmp_path: Path) -> RulingStore:
    return RulingStore(tmp_path / "cross")


def _put(store: RulingStore, payload: dict[str, Any], *, found_via: str = "seed") -> None:
    number = payload["rulingNumber"]
    depth = 0 if found_via == "seed" else 1
    store.write(number, payload, fetched_at=NOW, found_via=found_via, depth=depth)


def _rows(
    store: RulingStore,
    tmp_path: Path,
    hts: set[str] | None = None,
    by_year: dict[int, frozenset[str]] | None = None,
) -> list[dict[str, str]]:
    return build_rows(
        store, CollectConfig(seeds_dir=tmp_path), frozenset(hts or set()), by_year or {}
    )


def test_columns_have_no_private_fields() -> None:
    assert not {"subject", "text", "url", "seed_file"} & set(MANIFEST_COLUMNS)
    assert MANIFEST_COLUMNS.index("codes_in_hts_ruling_year") == (
        MANIFEST_COLUMNS.index("codes_in_hts") + 1
    )


def test_rows_sorted_and_joined(store: RulingStore, tmp_path: Path) -> None:
    _put(store, ruling_payload("N300002"))
    _put(
        store,
        ruling_payload(
            "N300001",
            tariffs="8544.42.9090; 8504.40.9580",
            related=["N222222", "N111111"],
            text="N300001\rSee NY N294311.",
        ),
    )
    rows = _rows(store, tmp_path)
    assert [r["ruling_number"] for r in rows] == ["N300001", "N300002"]
    first = rows[0]
    assert first["tariffs"] == "8504.40.9580;8544.42.9090"
    assert first["n_tariffs"] == "2"
    assert first["related"] == "N111111;N222222"
    assert first["cites"] == "N294311"
    assert first["kept"] == "true"
    assert first["exclusion_reason"] == ""
    assert first["operationally_revoked"] == "false"
    assert first["ruling_date"] == "2025-03-04"
    assert set(first) == set(MANIFEST_COLUMNS)


@pytest.mark.parametrize(
    ("tariffs", "hts", "expected"),
    [
        ("8507.60.0020", {"8507600020"}, "all"),
        ("8507.60.0020; 8504.40.9580", {"8507600020"}, "some"),
        ("8507.60.0020", set(), "none"),
        ("9504.10.0000", {"8507600020"}, "n/a"),
    ],
)
def test_codes_in_hts_values(
    store: RulingStore, tmp_path: Path, tariffs: str, hts: set[str], expected: str
) -> None:
    _put(store, ruling_payload("N300001", tariffs=tariffs))
    assert _rows(store, tmp_path, hts)[0]["codes_in_hts"] == expected


def test_codes_in_hts_ruling_year(store: RulingStore, tmp_path: Path) -> None:
    _put(store, ruling_payload("N300001", tariffs="8507.60.0020"))
    _put(store, ruling_payload("N300002", ruling_date="2027-02-01T00:00:00"))
    rows = _rows(store, tmp_path, hts=set(), by_year={2025: frozenset({"8507600020"})})
    assert rows[0]["codes_in_hts_ruling_year"] == "all"
    assert rows[0]["codes_in_hts"] == "none"
    assert rows[1]["codes_in_hts_ruling_year"] == "n/a"


def test_not_found_row(store: RulingStore, tmp_path: Path) -> None:
    store.write_not_found("N300009", fetched_at=NOW, found_via="cites:N300001", depth=1)
    (row,) = _rows(store, tmp_path)
    assert row["ruling_number"] == "N300009"
    assert row["kept"] == "false"
    assert row["exclusion_reason"] == "not_found"
    assert row["found_via"] == "cites:N300001"
    assert row["depth"] == "1"
    assert row["fetched_at"] == "2026-12-06T12:00:00+00:00"
    assert row["tariffs"] == ""
    assert row["raw_sha256"] == ""


def test_found_via_has_no_filename(store: RulingStore, tmp_path: Path) -> None:
    _put(store, ruling_payload("N300001"))
    assert _rows(store, tmp_path)[0]["found_via"] == "seed"


def test_excluded_row_has_reason(store: RulingStore, tmp_path: Path) -> None:
    _put(store, ruling_payload("H300001", collection="hq"))
    row = _rows(store, tmp_path)[0]
    assert (row["kept"], row["exclusion_reason"]) == ("false", "collection")


def test_csv_is_lf_and_stable(store: RulingStore, tmp_path: Path) -> None:
    _put(store, ruling_payload("N300001"))
    rows = _rows(store, tmp_path)
    path = tmp_path / "manifest" / "rulings.csv"
    write_rulings_csv(rows, path)
    first = path.read_bytes()
    write_rulings_csv(rows, path)
    assert path.read_bytes() == first
    assert b"\r\n" not in first
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == MANIFEST_COLUMNS
        assert [r["ruling_number"] for r in reader] == ["N300001"]


def _heading_line(markdown: str, heading: str) -> str:
    return next(line for line in markdown.splitlines() if line.startswith(f"| {heading} "))


def test_coverage_flags_low_headings(store: RulingStore, tmp_path: Path) -> None:
    for i in range(6):
        _put(store, ruling_payload(f"N30000{i}", tariffs="8507.60.0020"))
    for i in range(2):
        _put(store, ruling_payload(f"N31000{i}", tariffs="8544.42.9090"), found_via="cites:x")
    markdown = coverage_markdown(_rows(store, tmp_path), threshold=5, headings=["8501"])
    assert "LOW" not in _heading_line(markdown, "8507")
    assert "| 6 |" in _heading_line(markdown, "8507")
    assert "LOW" in _heading_line(markdown, "8544")
    assert "LOW" in _heading_line(markdown, "8501")
    assert "| 0 |" in _heading_line(markdown, "8501")


def test_coverage_counts_multi_heading_ruling_once_per_heading(
    store: RulingStore, tmp_path: Path
) -> None:
    _put(store, ruling_payload("N300001", tariffs="8507.60.0020; 8507.80.4000; 8504.40.9580"))
    markdown = coverage_markdown(_rows(store, tmp_path))
    assert _heading_line(markdown, "8507").startswith("| 8507 | 1 |")
    assert _heading_line(markdown, "8504").startswith("| 8504 | 1 |")


def test_coverage_funnel(store: RulingStore, tmp_path: Path) -> None:
    _put(store, ruling_payload("N300001"))
    _put(store, ruling_payload("H300002", collection="hq"))
    store.write_not_found("N300009", fetched_at=NOW, found_via="seed", depth=0)
    markdown = coverage_markdown(_rows(store, tmp_path))
    assert "| Total rulings checked | 3 |" in markdown
    assert "| Not found | 1 |" in markdown
    assert "| Excluded: collection | 1 |" in markdown
    assert "| Kept | 1 |" in markdown


def test_codes_in_hts_accepts_a_code_that_prefixes_a_valid_line(
    store: RulingStore, tmp_path: Path
) -> None:
    # The HTS may list a tariff line only at 10 digits (8518.22.0000), so the 8-digit
    # form a ruling writes (8518.22.00) is still a valid line.
    _put(store, ruling_payload("N300001", tariffs="8518.22.00"))
    rows = _rows(store, tmp_path, {"8518220000"}, {2025: frozenset({"8518220000"})})
    assert rows[0]["codes_in_hts"] == "all"
    assert rows[0]["codes_in_hts_ruling_year"] == "all"
