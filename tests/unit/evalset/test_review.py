from pathlib import Path

import pytest

from tariff_classifier.evalset.review import REVIEW_COLUMNS, ReviewError, read_review, review_bytes
from tariff_classifier.evalset.select import select

from .cands import cand, singletons


def test_missing_review_is_empty(tmp_path: Path) -> None:
    assert read_review(tmp_path / "review.csv") == []


def test_review_csv_tolerates_excel_edits(tmp_path: Path) -> None:  # Review Focus 4
    p = tmp_path / "review.csv"
    header = ",".join(REVIEW_COLUMNS)
    p.write_bytes(f"﻿{header}\r\nN300001 ,dev,in_scope,8504, OK ,,\r\n".encode())
    [row] = read_review(p)
    assert (row.ruling_number, row.status) == ("N300001", "ok")


def test_unknown_status_names_the_ruling(tmp_path: Path) -> None:
    p = tmp_path / "review.csv"
    p.write_text(",".join(REVIEW_COLUMNS) + "\nN300001,dev,in_scope,8504,maybe,,\n")
    with pytest.raises(ReviewError, match="N300001"):
        read_review(p)


def test_review_bytes_round_trip_sorted_lf_no_bom(tmp_path: Path) -> None:
    rows = select([cand("N300002"), cand("N300001")], singletons(["N300001", "N300002"]), 2, [])
    data = review_bytes(rows)
    assert not data.startswith(b"\xef\xbb\xbf") and b"\r" not in data
    (tmp_path / "r.csv").write_bytes(data)
    assert read_review(tmp_path / "r.csv") == sorted(
        rows, key=lambda r: (r.kind, r.stratum, r.ruling_number)
    )
