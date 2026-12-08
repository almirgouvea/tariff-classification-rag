import json
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tariff_classifier.evalset.cli import main
from tariff_classifier.evalset.review import ReviewRow, Status, read_review, review_bytes
from tariff_classifier.sources.cross import RulingStore
from tariff_classifier.sources.manifest import write_rulings_csv

from ..sources.fixtures import ruling_payload
from .rows import manifest_row
from .texts import ruling_text

NOW = datetime(2026, 12, 8, tzinfo=UTC)
PUBLISHED = ("dev.jsonl", "test.jsonl", "index_exclusions.csv")


@dataclass
class Tree:
    data: Path
    evals: Path


def _company(number: str) -> str:
    """An invented one-word company name per ruling, e.g. N300101 -> Qdaabab."""
    return "Q" + "".join("abcdefghij"[int(d)] for d in number[1:])


def _description(number: str, company: str) -> str:
    words = " ".join(f"{number.lower()}w{j}" for j in range(40))
    return f"The merchandise under consideration is a device sold by {company} with {words}."


def _add(
    store: RulingStore,
    rows: list[dict[str, str]],
    number: str,
    code: str,
    company: str,
    twin_of: str | None = None,
    **row: str,
) -> None:
    description = _description(twin_of or number, company)
    text = ruling_text(number, company=f"{company} Inc.", description=description)
    store.write(
        number,
        ruling_payload(number, tariffs=code, text=text),
        fetched_at=NOW,
        found_via="seed",
        depth=0,
    )
    rows.append(manifest_row(ruling_number=number, tariffs=code, **row))


COMPANIES = [_company(f"N3001{i:02d}") for i in range(12)] + [
    _company(f"N3002{i:02d}") for i in range(4)
]


def _make_tree(tmp_path: Path, shared_company: str | None = None, oos_twins: bool = False) -> Tree:
    data, evals = tmp_path / "data", tmp_path / "evals"
    store = RulingStore(data / "raw" / "cross")
    rows: list[dict[str, str]] = []
    for i in range(12):
        number = f"N3001{i:02d}"
        code = "8504.40.9580" if i < 6 else "8518.30.2000"
        _add(store, rows, number, code, shared_company or _company(number))
    oos = {
        "kept": "false",
        "exclusion_reason": "chapter",
        "codes_in_hts": "n/a",
        "codes_in_hts_ruling_year": "n/a",
    }
    for i in range(4):
        number = f"N3002{i:02d}"
        code = "8471.30.0100" if i < 2 else "9031.80.8085"
        twin = "N300200" if oos_twins and number == "N300201" else None
        company = _company(twin or number)
        _add(store, rows, number, code, company, twin, **oos)
    write_rulings_csv(rows, data / "manifest" / "rulings.csv")
    return Tree(data, evals)


@pytest.fixture
def tree(tmp_path: Path) -> Tree:
    return _make_tree(tmp_path)


def run(tree: Tree) -> int:
    return main(
        ["build"], data_dir=tree.data, evals_dir=tree.evals, in_scope_total=4, out_of_scope_total=2
    )


def set_status(tree: Tree, status: Status, only: str | None = None) -> list[ReviewRow]:
    path = tree.evals / "review.csv"
    rows = [
        r.model_copy(update={"status": status})
        if r.status != "drop" and (only is None or r.ruling_number == only)
        else r
        for r in read_review(path)
    ]
    path.write_bytes(review_bytes(rows))
    return rows


def test_first_build_writes_review_and_drafts_but_does_not_publish(tree: Tree) -> None:
    assert run(tree) == 0
    rows = read_review(tree.evals / "review.csv")
    assert len(rows) == 6 and {r.status for r in rows} == {"pending"}
    drafts = (tree.data / "raw" / "evalset" / "drafts.jsonl").read_text(encoding="utf-8")
    assert len(drafts.splitlines()) == 6 and "[requester]" in drafts
    assert not any(company in drafts for company in COMPANIES)
    assert not any((tree.evals / p).exists() for p in PUBLISHED)


def test_build_publishes_when_all_reviewed_and_is_byte_stable(tree: Tree) -> None:
    run(tree)
    set_status(tree, "ok")
    assert run(tree) == 0
    names = (*PUBLISHED, "review.csv")
    first = {p: (tree.evals / p).read_bytes() for p in names}
    assert run(tree) == 0
    assert first == {p: (tree.evals / p).read_bytes() for p in names}
    published = first["dev.jsonl"] + first["test.jsonl"]
    assert b"Roe" not in published
    assert not any(company.encode() in published for company in COMPANIES)
    assert published.count(b'"out_of_scope"') == 2
    cases = [json.loads(line) for line in published.decode().splitlines()]
    assert sum(c["set"] == "dev" for c in cases) == 3
    assert all(c["index_support"] == 4 for c in cases if c["kind"] == "in_scope")


def test_edit_files_are_used_and_missing_ones_fail(
    tree: Tree, capsys: pytest.CaptureFixture[str]
) -> None:
    run(tree)
    rows = set_status(tree, "edit")
    assert run(tree) == 1
    assert "edits" in capsys.readouterr().err
    edits = tree.data / "raw" / "evalset" / "edits"
    edits.mkdir(parents=True)
    for r in rows:
        (edits / f"{r.ruling_number}.txt").write_text(
            _description(r.ruling_number, "a vendor") + " Edited.\r\n"
        )
    assert run(tree) == 0
    assert (tree.evals / "dev.jsonl").read_text(encoding="utf-8").count("Edited.") == 3


def test_drop_gets_a_replacement_and_unpublishes(tree: Tree) -> None:
    run(tree)
    set_status(tree, "ok")
    run(tree)
    first = read_review(tree.evals / "review.csv")[0]
    set_status(tree, "drop", only=first.ruling_number)
    assert run(tree) == 0
    rows = read_review(tree.evals / "review.csv")
    [new] = [r for r in rows if r.replaces == first.ruling_number]
    assert new.status == "pending" and new.set == first.set
    assert not any((tree.evals / p).exists() for p in PUBLISHED)


def test_reviewed_row_that_is_no_longer_a_candidate_fails(
    tree: Tree, capsys: pytest.CaptureFixture[str]
) -> None:
    run(tree)
    path = tree.evals / "review.csv"
    rows = read_review(path)
    stray = rows[0].model_copy(update={"ruling_number": "N399999"})
    path.write_bytes(review_bytes([stray, *rows[1:]]))
    assert run(tree) == 1
    assert "N399999" in capsys.readouterr().err


def test_requester_cap_limits_the_pool(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    shared = _make_tree(tmp_path, shared_company="Qzorbo")
    assert run(shared) == 1  # 12 in-scope rulings, one requester, cap 3: 4 cases impossible
    assert "only 3" in capsys.readouterr().err


def test_missing_manifest_exits_2(tmp_path: Path) -> None:
    assert main(["build"], data_dir=tmp_path / "data", evals_dir=tmp_path / "evals") == 2


def test_out_of_scope_twins_are_never_both_cases(tmp_path: Path) -> None:
    tree = _make_tree(tmp_path, oos_twins=True)
    code = main(
        ["build"], data_dir=tree.data, evals_dir=tree.evals, in_scope_total=4, out_of_scope_total=3
    )
    assert code == 0
    numbers = {r.ruling_number for r in read_review(tree.evals / "review.csv")}
    assert not {"N300200", "N300201"} <= numbers


def test_ruling_without_requester_terms_is_not_a_candidate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tree = _make_tree(tmp_path)
    store = RulingStore(tree.data / "raw" / "cross")
    text = ruling_text(
        "N300100",
        addressee="",
        company="",
        street="",
        city="",
        dear="Sir or Madam",
        description=_description("N300100", "a vendor"),
    )
    store.write(
        "N300100",
        ruling_payload("N300100", tariffs="8504.40.9580", text=text),
        fetched_at=NOW,
        found_via="seed",
        depth=0,
    )
    code = main(
        ["build"], data_dir=tree.data, evals_dir=tree.evals, in_scope_total=12, out_of_scope_total=2
    )
    assert code == 1  # fail closed: the gate would have nothing to check
    assert "only 11" in capsys.readouterr().err


def test_empty_raw_cache_exits_2(tree: Tree, capsys: pytest.CaptureFixture[str]) -> None:
    shutil.rmtree(tree.data / "raw" / "cross")
    assert run(tree) == 2
    assert "collect-rulings" in capsys.readouterr().err


def test_reviewed_row_without_raw_text_asks_for_collection_not_drop(
    tree: Tree, capsys: pytest.CaptureFixture[str]
) -> None:
    run(tree)
    [first, *_] = read_review(tree.evals / "review.csv")
    RulingStore(tree.data / "raw" / "cross").path(first.ruling_number).unlink()
    assert run(tree) == 1
    err = capsys.readouterr().err
    assert first.ruling_number in err and "collect-rulings" in err and "drop" not in err
