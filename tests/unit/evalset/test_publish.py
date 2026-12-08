import json
from datetime import date
from pathlib import Path

import pytest

from tariff_classifier.evalset.describe import normalize_space
from tariff_classifier.evalset.pool import Candidate, Kind
from tariff_classifier.evalset.publish import (
    EvalCase,
    PublishError,
    build_cases,
    exclusions_bytes,
    index_exclusions,
    jsonl_bytes,
    read_edit,
    with_index_support,
)
from tariff_classifier.evalset.review import ReviewRow, SetName, Status

from .cands import cand
from .rows import manifest_row
from .texts import DEFAULT_DESCRIPTION

DESCRIPTION = normalize_space(DEFAULT_DESCRIPTION)


def case(number: str, set: SetName = "dev", code: str = "8504.40.9580") -> EvalCase:
    return EvalCase(
        id=number,
        set=set,
        kind="in_scope",
        description=DESCRIPTION,
        expected_code=code,
        heading=code[:4],
        index_support=None,
        ruling_date=date(2025, 5, 2),
        source_url=f"https://rulings.cbp.gov/ruling/{number}",
    )


def review_row(
    number: str, status: Status = "ok", set: SetName = "dev", kind: Kind = "in_scope"
) -> ReviewRow:
    return ReviewRow(ruling_number=number, set=set, kind=kind, stratum="8504", status=status)


def cands(*extra: Candidate) -> dict[str, Candidate]:
    return {c.ruling_number: c for c in (cand("N300001"), *extra)}


def test_build_cases_in_and_out_of_scope() -> None:
    rows = [review_row("N300001"), review_row("N300002", set="test", kind="out_of_scope")]
    got = build_cases(
        rows,
        cands(cand("N300002", stratum="84", kind="out_of_scope")),
        {"N300001": DESCRIPTION, "N300002": DESCRIPTION},
        {"N300001": frozenset(), "N300002": frozenset()},
    )
    assert [(c.id, c.set, c.kind, c.expected_code, c.heading) for c in got] == [
        ("N300001", "dev", "in_scope", "8504.00.0000", "8504"),
        ("N300002", "test", "out_of_scope", None, None),
    ]
    assert got[0].source_url == "https://rulings.cbp.gov/ruling/N300001"


def test_dropped_rows_are_not_cases_and_pending_rows_are_refused() -> None:
    dropped = review_row("N300002", status="drop")
    assert [
        c.id
        for c in build_cases(
            [review_row("N300001"), dropped],
            cands(),
            {"N300001": DESCRIPTION},
            {"N300001": frozenset()},
        )
    ] == ["N300001"]
    with pytest.raises(PublishError, match="N300001"):
        build_cases(
            [review_row("N300001", status="pending")],
            cands(),
            {"N300001": DESCRIPTION},
            {"N300001": frozenset()},
        )


def test_gate_blocks_requester_left_in_an_edit() -> None:
    rows = [review_row("N300001", status="edit")]
    with pytest.raises(PublishError, match="N300001") as err:
        build_cases(
            rows,
            cands(),
            {"N300001": DESCRIPTION + " Made by Roe."},
            {"N300001": frozenset({"Roe"})},
        )
    assert "Roe" not in str(err.value)


def test_edit_that_reintroduces_a_code_is_rejected() -> None:
    with pytest.raises(PublishError, match="N300001"):
        build_cases(
            [review_row("N300001", status="edit")],
            cands(),
            {"N300001": DESCRIPTION + " It is 8504.40."},
            {"N300001": frozenset()},
        )


def test_edit_file_from_windows_is_normalized(tmp_path: Path) -> None:  # Review Focus 3
    p = tmp_path / "N300001.txt"
    p.write_bytes(("﻿" + DESCRIPTION.replace(". ", ".\r\n") + "\r\n\r\n").encode())
    assert read_edit(p) == DESCRIPTION


def test_exclusions_cover_cases_twins_and_revokers_but_not_citers() -> None:
    cases = [case("N300001", set="dev"), case("N300002", set="test")]
    groups = {"N300001": frozenset({"N300001", "N300009"}), "N300002": frozenset({"N300002"})}
    manifest = [
        manifest_row(ruling_number="N300020", revokes="N300002"),
        manifest_row(ruling_number="N300021", modifies="N300001;N399999"),
        manifest_row(ruling_number="N300022", cites="N300001"),
    ]
    assert index_exclusions(cases, groups, manifest) == [
        ("N300001", "dev_case"),
        ("N300002", "test_case"),
        ("N300009", "twin_of:N300001"),
        ("N300020", "revokes:N300002"),
        ("N300021", "modifies:N300001"),
    ]


def test_index_support_counts_remaining_kept_rulings_of_the_heading() -> None:
    manifest = [manifest_row(ruling_number=f"N30010{i}") for i in range(3)]
    manifest.append(manifest_row(ruling_number="N300200", kept="false", exclusion_reason="date"))
    manifest.append(manifest_row(ruling_number="N300201", tariffs="8517.62.0090"))
    [c] = with_index_support([case("N300001")], manifest, excluded={"N300100"})
    assert c.index_support == 2


def test_index_support_stays_none_out_of_scope() -> None:
    oos = case("N300001").model_copy(
        update={"kind": "out_of_scope", "expected_code": None, "heading": None}
    )
    assert with_index_support([oos], [manifest_row()], excluded=set())[0].index_support is None


def test_jsonl_is_byte_stable_and_one_object_per_line() -> None:
    cases = [case("N300002"), case("N300001")]
    data = jsonl_bytes(cases)
    assert data == jsonl_bytes(list(reversed(cases)))
    assert b"\r" not in data and data.endswith(b"\n")
    lines = data.decode().splitlines()
    assert [json.loads(line)["id"] for line in lines] == ["N300001", "N300002"]
    assert list(json.loads(lines[0])) == list(EvalCase.model_fields)


def test_exclusions_bytes() -> None:
    assert exclusions_bytes([("N1", "dev_case")]) == b"ruling_number,reason\nN1,dev_case\n"
