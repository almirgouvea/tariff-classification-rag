import json
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from tariff_classifier.domain.models import Classification, HTSCode
from tariff_classifier.evaluation.runner import (
    RunError,
    config_sha256,
    execute,
    file_sha256,
    git_state,
    load_cases,
    read_predictions,
)

from .cases import case, pred


def fake_clock() -> Callable[[], float]:
    ticks = iter(range(1000))
    return lambda: next(ticks) * 0.5


def test_execute_writes_one_line_per_case_and_only_passes_the_description(
    tmp_path: Path,
) -> None:
    seen: list[str] = []

    def classify(text: str) -> Classification:
        seen.append(text)
        return Classification(code=HTSCode.parse("8504.40.9580"), cost_usd=0.002)

    cases = [case("N1", "8504.40.9580"), case("N2", "8518.30.2000")]
    out = execute(cases, classify, tmp_path / "p.jsonl", clock=fake_clock())
    assert seen == [c.description for c in cases]
    assert out["N1"].code == "8504.40.9580" and out["N1"].latency_s == 0.5
    assert out["N1"].cost_usd == 0.002
    assert len((tmp_path / "p.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_classifier_exception_records_only_its_class(tmp_path: Path) -> None:
    def classify(text: str) -> Classification:
        raise RuntimeError("api key sk-secret-123 rejected")

    out = execute([case("N1", "8504.40.9580")], classify, tmp_path / "p.jsonl")
    assert out["N1"].error == "RuntimeError" and out["N1"].code is None
    assert "sk-secret" not in (tmp_path / "p.jsonl").read_text(encoding="utf-8")


def test_resume_skips_done_cases_and_retries_errors(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    path.write_text(
        pred("N1", "8504.40.9580").model_dump_json()
        + "\n"
        + pred("N2", error="TimeoutError").model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    calls: list[str] = []

    def classify(text: str) -> Classification:
        calls.append(text)
        return Classification(code=None)

    cases = [case("N1", "8504.40.9580"), case("N2", "8518.30.2000"), case("N3", "8544.42.9090")]
    out = execute(cases, classify, path)
    assert calls == [cases[1].description, cases[2].description]
    assert out["N2"].error is None and set(out) == {"N1", "N2", "N3"}
    assert set(read_predictions(path)) == {"N1", "N2", "N3"}


def test_truncated_last_line_is_ignored_and_rewritten(tmp_path: Path) -> None:  # Focus 1
    path = tmp_path / "p.jsonl"
    path.write_text(
        pred("N1", "8504.40.9580").model_dump_json() + '\n{"id": "N2", "co', encoding="utf-8"
    )
    assert set(read_predictions(path)) == {"N1"}
    cases = [case("N1", "8504.40.9580"), case("N2", "8518.30.2000")]
    execute(cases, lambda text: Classification(code=None), path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and [json.loads(line)["id"] for line in lines] == ["N1", "N2"]


def test_bad_line_in_the_middle_raises(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    path.write_text("not json\n" + pred("N1").model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(RunError, match="line 1"):
        read_predictions(path)


def test_missing_predictions_file_reads_as_empty(tmp_path: Path) -> None:
    assert read_predictions(tmp_path / "none.jsonl") == {}


def test_keyboard_interrupt_propagates_and_keeps_written_lines(tmp_path: Path) -> None:  # Focus 3
    def classify(text: str) -> Classification:
        if "N2" in text:
            raise KeyboardInterrupt
        return Classification(code=None)

    path = tmp_path / "p.jsonl"
    with pytest.raises(KeyboardInterrupt):
        execute([case("N1", "8504.40.9580"), case("N2", "8518.30.2000")], classify, path)
    assert set(read_predictions(path)) == {"N1"}


def test_load_cases_and_file_hash(tmp_path: Path) -> None:
    path = tmp_path / "dev.jsonl"
    cases = [case("N1", "8504.40.9580"), case("N9", None)]
    path.write_text("".join(c.model_dump_json() + "\n" for c in cases) + "\n", encoding="utf-8")
    assert load_cases(path) == cases
    assert len(file_sha256(path)) == 64


def test_config_hash_ignores_key_order() -> None:
    assert config_sha256({"a": "1", "b": "2"}) == config_sha256({"b": "2", "a": "1"})
    assert config_sha256({"a": "1"}) != config_sha256({"a": "2"})


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def test_git_state_ignores_run_files(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "commit", "-q", "-m", "init")
    run_dir = tmp_path / "evals" / "runs" / "x"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text("{}", encoding="utf-8")
    commit, dirty = git_state(tmp_path)
    assert len(commit) == 40 and not dirty
    (tmp_path / "other.txt").write_text("b", encoding="utf-8")
    assert git_state(tmp_path) == (commit, True)


def test_abstain_reason_is_written_to_predictions(tmp_path: Path) -> None:
    def classify(text: str) -> Classification:
        return Classification(code=None, abstain_reason="refused", cost_usd=0.002)

    path = tmp_path / "p.jsonl"
    execute([case("N1", "8504.40.9580")], classify, path)
    line = json.loads(path.read_text(encoding="utf-8"))
    assert line["abstain_reason"] == "refused" and line["cost_usd"] == 0.002
    assert read_predictions(path)["N1"].abstain_reason == "refused"


def test_old_prediction_lines_without_reason_still_read(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    path.write_text('{"id": "N1", "code": null, "latency_s": 1.0}\n', encoding="utf-8")
    assert read_predictions(path)["N1"].abstain_reason is None


def test_runner_records_steps(tmp_path: Path) -> None:
    def classify(text: str) -> Classification:
        return Classification(code=HTSCode(digits="8504409580"), steps=("model", "search", "model"))

    path = tmp_path / "p.jsonl"
    execute([case("N1", "8504.40.9580")], classify, path)
    assert read_predictions(path)["N1"].steps == ("model", "search", "model")


def test_runner_records_tokens(tmp_path: Path) -> None:
    def classify(text: str) -> Classification:
        return Classification(code=None, input_tokens=120, output_tokens=40)

    path = tmp_path / "p.jsonl"
    execute([case("N1", "8504.40.9580")], classify, path)
    p = read_predictions(path)["N1"]
    assert (p.input_tokens, p.output_tokens) == (120, 40)


class StatusError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"provider said {status_code} for key sk-secret-123")
        self.status_code = status_code


def test_classifier_exception_with_a_status_records_class_and_status(tmp_path: Path) -> None:
    def classify(text: str) -> Classification:
        raise StatusError(410)

    out = execute([case("N1", "8504.40.9580")], classify, tmp_path / "p.jsonl")
    assert out["N1"].error == "StatusError:410"
    assert "sk-secret" not in (tmp_path / "p.jsonl").read_text(encoding="utf-8")
