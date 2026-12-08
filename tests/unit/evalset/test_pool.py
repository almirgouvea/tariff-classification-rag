from pathlib import Path

import pytest

from tariff_classifier.evalset.pool import (
    chapter85_headings,
    in_scope_candidates,
    out_of_scope_candidates,
    read_manifest,
)
from tariff_classifier.sources.manifest import write_rulings_csv

from .rows import manifest_row


def _oos(number: str, tariffs: str, reason: str = "chapter") -> dict[str, str]:
    return manifest_row(
        ruling_number=number,
        kept="false",
        exclusion_reason=reason,
        tariffs=tariffs,
        codes_in_hts="n/a",
        codes_in_hts_ruling_year="n/a",
    )


def test_kept_single_chapter85_code_is_in_scope_candidate() -> None:
    [c] = in_scope_candidates([manifest_row(ruling_number="N300001")])
    assert (c.ruling_number, c.kind, c.stratum, c.code) == (
        "N300001",
        "in_scope",
        "8504",
        "8504.40.9580",
    )
    assert c.ruling_date.isoformat() == "2025-05-02"


def test_9903_codes_are_ignored() -> None:
    assert len(in_scope_candidates([manifest_row(tariffs="8544.49.3080;9903.02.56")])) == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"kept": "false", "exclusion_reason": "chapter"},
        {"tariffs": "8504.40.9580;8517.62.0090"},
        {"tariffs": "8504.40.9580;3926.90.9989"},
        {"codes_in_hts": "none"},
        {"codes_in_hts_ruling_year": "some"},
        {"operationally_revoked": "true"},
        {"revoked_by": "N399999"},
        {"modified_by": "N399999"},
        {"ruling_number": "N350730"},
    ],
)
def test_rejected_in_scope(overrides: dict[str, str]) -> None:
    assert in_scope_candidates([manifest_row(**overrides)]) == []


def test_in_scope_candidates_are_sorted_by_number() -> None:
    rows = [manifest_row(ruling_number="N300002"), manifest_row(ruling_number="N300001")]
    assert [c.ruling_number for c in in_scope_candidates(rows)] == ["N300001", "N300002"]


def test_out_of_scope_takes_single_code_chapter_84_or_90() -> None:
    rows = [
        _oos("N300010", "8471.30.0100"),
        _oos("N300011", "9031.80.8085;9903.01.25"),
        _oos("N300012", "6109.10.0012"),
        _oos("N300013", "8471.30.0100;8473.30.1180"),
        _oos("N300014", "8471.30.0100", reason="date"),
        _oos("N300015", "8471.30.0100;8504.40.9580"),
    ]
    got = out_of_scope_candidates(rows)
    assert [(c.ruling_number, c.stratum, c.kind) for c in got] == [
        ("N300010", "84", "out_of_scope"),
        ("N300011", "90", "out_of_scope"),
    ]


def test_out_of_scope_skips_revoked() -> None:
    assert out_of_scope_candidates([{**_oos("N300010", "8471.30.0100"), "revoked_by": "N1"}]) == []


def test_chapter85_headings() -> None:
    row = manifest_row(tariffs="8504.40.9580;8517.62.0090;9903.02.56;3926.90.9989")
    assert chapter85_headings(row) == {"8504", "8517"}


def test_read_manifest_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "rulings.csv"
    write_rulings_csv([manifest_row()], path)
    assert read_manifest(path) == [manifest_row()]
