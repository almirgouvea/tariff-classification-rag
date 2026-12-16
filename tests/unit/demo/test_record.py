"""Recording the demo answers with a fake service: order, matches, and nothing half-written."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from langchain_core.runnables import RunnableConfig

from tariff_classifier.demo.record import (
    Example,
    load_examples,
    matches,
    record,
    write_recording,
)
from tariff_classifier.evaluation.scoring import Prediction
from tariff_classifier.rag.vector_rag import RagResult
from tests.unit.api.fakes import fake_service, rag_result

NOW = datetime(2026, 12, 16, 12, tzinfo=UTC)
REPO_EXAMPLES = Path("demo/examples.json")
TEST_CASES = Path("evals/test.jsonl")
PUBLISHED = Path("evals/runs/20261215-195519-rag-vector-test/predictions.jsonl")


def example(
    id: str = "N300001", expected: str | None = "8517.62.0010", kind: str = "in_scope"
) -> Example:
    return Example(
        id=id, title="A router", description="A wifi router.", expected_code=expected, kind=kind
    )


def test_matches_rule() -> None:
    assert matches(example(expected="8517.62.0010"), "8517.62.0010")
    assert not matches(example(expected="8517.62.0010"), "8517.62.0090")  # 8 digits only
    assert not matches(example(expected="8517.62.0010"), None)
    oos = example(expected=None, kind="out_of_scope")
    assert matches(oos, None, "out_of_scope")
    assert not matches(oos, None, "unparsable")  # a failed answer is not the right call
    assert not matches(oos, None)
    assert not matches(example(expected=None, kind="out_of_scope"), "8517.62.0010")


def test_records_in_order_without_request_id() -> None:
    asked: list[str] = []

    def answer(description: str, config: RunnableConfig | None) -> RagResult:
        asked.append(description)
        return rag_result()

    service = fake_service(answer=answer)
    examples = [example("N1"), example("N2", expected="8517.62.0000")]
    ticks = iter([0.0, 1.5, 2.0, 2.25])
    recording = record(service, examples, now=NOW, commit="abc123", clock=lambda: next(ticks))
    assert [r.id for r in recording.answers] == ["N1", "N2"]
    assert asked == ["A wifi router.", "A wifi router."]
    assert [r.answer.latency_ms for r in recording.answers] == [1500, 250]
    assert [r.answer.code for r in recording.answers] == ["8517.62.00", "8517.62.00"]
    assert "request_id" not in recording.model_dump_json()
    assert recording.config == dict(service.config) and recording.commit == "abc123"


def test_recorded_match_uses_the_answer() -> None:
    service = fake_service(answer=lambda d, c: rag_result(code="8517.62.0010"))
    recording = record(service, [example()], now=NOW, commit="c")
    assert recording.answers[0].matches is True


def test_write_is_atomic(tmp_path: Path) -> None:
    service = fake_service()
    path = tmp_path / "answers.json"
    write_recording(path, record(service, [example()], now=NOW, commit="c"))
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["answers"][0]["id"] == "N300001"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["answers.json"]
    assert path.read_bytes().endswith(b"}\n") and b"\r\n" not in path.read_bytes()


def test_load_examples_rejects_duplicates_and_unknown_ids(tmp_path: Path) -> None:
    cases = tmp_path / "test.jsonl"
    cases.write_text(
        json.dumps(
            {
                "id": "N1",
                "set": "test",
                "kind": "in_scope",
                "description": "A router.",
                "expected_code": "8517.62.0010",
                "heading": "8517",
                "index_support": 1,
                "ruling_date": "2026-01-01",
                "source_url": "https://rulings.cbp.gov/ruling/N1",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    listed = tmp_path / "examples.json"
    listed.write_text(json.dumps([{"id": "N1", "title": "Router"}]), encoding="utf-8")
    [loaded] = load_examples(listed, cases)
    assert loaded.description == "A router." and loaded.expected_code == "8517.62.0010"
    listed.write_text(json.dumps([{"id": "N1", "title": "a"}, {"id": "N1", "title": "b"}]))
    with pytest.raises(ValueError, match="duplicate"):
        load_examples(listed, cases)
    listed.write_text(json.dumps([{"id": "N9", "title": "a"}]))
    with pytest.raises(ValueError, match="not in the test set"):
        load_examples(listed, cases)
    listed.write_text(json.dumps([{"title": "no id"}]))
    with pytest.raises(ValueError, match="invalid examples file"):
        load_examples(listed, cases)


def test_repo_examples_were_correct_in_the_published_run() -> None:
    examples = load_examples(REPO_EXAMPLES, TEST_CASES)
    assert len(examples) == 9
    published = {
        p.id: p
        for p in (Prediction.model_validate_json(line) for line in PUBLISHED.open(encoding="utf-8"))
    }
    for ex in examples:
        prediction = published[ex.id]
        assert matches(ex, prediction.code, prediction.abstain_reason), ex.id
        if ex.kind == "in_scope":
            assert len(prediction.cited_rulings) >= 1, ex.id


def test_write_leaves_other_temporary_files_alone(tmp_path: Path) -> None:
    other = tmp_path / "answers.tmp"
    other.write_bytes(b"another recording in progress\n")
    write_recording(
        tmp_path / "answers.json", record(fake_service(), [example()], now=NOW, commit="c")
    )
    assert other.read_bytes() == b"another recording in progress\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["answers.json", "answers.tmp"]
