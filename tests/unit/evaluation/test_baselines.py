from pathlib import Path

import pytest

from tariff_classifier.evaluation.baselines import always_abstain, most_common_code, read_exclusions
from tariff_classifier.evaluation.registry import CLASSIFIERS
from tariff_classifier.sources.manifest import write_rulings_csv

from ..evalset.rows import manifest_row

ROWS = [
    manifest_row(ruling_number="N1", tariffs="8518.90.8100"),
    manifest_row(ruling_number="N2", tariffs="8518.90.8100;9903.88.15"),
    manifest_row(ruling_number="N3", tariffs="8544.42.9090"),
    manifest_row(ruling_number="N4", tariffs="8544.42.9090"),
    manifest_row(ruling_number="N5", tariffs="8544.42.9090"),
    manifest_row(ruling_number="N6", tariffs="8471.30.0100", kept="false"),
]


def test_always_abstain() -> None:
    assert always_abstain("anything").code is None


def test_baselines_report_a_cost_of_zero(tmp_path: Path) -> None:
    assert always_abstain("anything").cost_usd == 0.0
    data_dir, evals_dir = tmp_path / "data", tmp_path / "evals"
    write_rulings_csv(ROWS, data_dir / "manifest" / "rulings.csv")
    evals_dir.mkdir()
    (evals_dir / "index_exclusions.csv").write_text("ruling_number,reason\n", encoding="utf-8")
    classify, _ = CLASSIFIERS["most-common"](data_dir, evals_dir)
    assert classify("x").cost_usd == 0.0


def test_most_common_code_uses_only_index_rulings() -> None:
    assert str(most_common_code(ROWS, excluded={"N5"})) == "8518.90.8100"  # tie 2-2: smallest
    assert str(most_common_code(ROWS, excluded=set())) == "8544.42.9090"


def test_most_common_code_without_candidates_raises() -> None:
    with pytest.raises(ValueError):
        most_common_code([], excluded=set())


def test_read_exclusions_tolerates_a_bom(tmp_path: Path) -> None:
    path = tmp_path / "index_exclusions.csv"
    path.write_bytes(b"\xef\xbb\xbfruling_number,reason\nN5,dev_case\nN7,twin_of:N5\n")
    assert read_exclusions(path) == {"N5", "N7"}


def test_registry_builds_most_common_with_its_code_in_config(tmp_path: Path) -> None:
    data_dir, evals_dir = tmp_path / "data", tmp_path / "evals"
    write_rulings_csv(ROWS, data_dir / "manifest" / "rulings.csv")
    evals_dir.mkdir()
    (evals_dir / "index_exclusions.csv").write_text("ruling_number,reason\n", encoding="utf-8")
    classify, config = CLASSIFIERS["most-common"](data_dir, evals_dir)
    assert config == {"code": "8544.42.9090"}
    assert str(classify("x").code) == "8544.42.9090"
    abstain, abstain_config = CLASSIFIERS["always-abstain"](data_dir, evals_dir)
    assert abstain("x").code is None and abstain_config == {}
