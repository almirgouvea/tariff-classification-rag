import json
from collections.abc import Mapping
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import psycopg
import pytest
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field

from tariff_classifier.config import Settings
from tariff_classifier.domain.models import Classification, HTSCode
from tariff_classifier.evaluation.cli import main
from tariff_classifier.evaluation.registry import (
    CLASSIFIERS,
    Classifier,
    Factory,
    FactoryContext,
    open_retriever,
)
from tariff_classifier.evaluation.runner import RunError, file_sha256
from tariff_classifier.ingestion.embedding import EMBEDDINGS
from tariff_classifier.retrieval.search import SearchSpec
from tariff_classifier.retrieval.vector import StoredCollection

from .cases import case
from .test_retrieval import res

DEV = [case("N1", "8504.40.9580", 0), case("N2", "8518.30.2000", 3), case("N9", None)]
TEST = [case("N3", "8544.42.9090", 7, set="test"), case("N8", None, set="test")]
ANSWERS = {c.description: c.expected_code for c in DEV + TEST}
NOW = datetime(2026, 12, 9, 12, 0, 0, tzinfo=UTC)
REMINDER = "rule 9: the test set only reports a configuration already chosen"


def _perfect(config: dict[str, str] | None = None) -> Factory:
    def factory(context: FactoryContext) -> Classifier:
        def classify(text: str) -> Classification:
            code = ANSWERS[text]
            return Classification(code=HTSCode.parse(code) if code else None, cost_usd=0.001)

        return Classifier(classify, dict(config or {}))

    return factory


def _boom(context: FactoryContext) -> Classifier:
    def classify(text: str) -> Classification:
        if "N2" in text:
            raise RuntimeError("api key sk-secret-123 rejected")
        return Classification(code=None)

    return Classifier(classify, {})


@pytest.fixture
def evals(tmp_path: Path) -> Path:
    evals = tmp_path / "evals"
    evals.mkdir()
    for name, cases in (("dev", DEV), ("test", TEST)):
        text = "".join(c.model_dump_json() + "\n" for c in cases)
        (evals / f"{name}.jsonl").write_text(text, encoding="utf-8")
    (evals / "index_exclusions.csv").write_text(
        "ruling_number,reason\nN000001,dev_case\n", encoding="utf-8"
    )
    return evals


def run(
    evals: Path,
    *argv: str,
    classifiers: Mapping[str, Factory] | None = None,
    git: tuple[str, bool] = ("abc123", False),
    now: datetime = NOW,
    environ: Mapping[str, str] | None = None,
) -> int:
    return main(
        list(argv),
        data_dir=evals.parent / "data",
        evals_dir=evals,
        classifiers=classifiers or {"perfect": _perfect(), "boom": _boom},
        git=lambda: git,
        now=lambda: now,
        environ=environ or {},
    )


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def test_run_writes_the_three_files_and_scores_perfectly(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(evals, "run", "--classifier", "perfect") == 0
    [run_dir] = (evals / "runs").iterdir()
    assert run_dir.name == "20261209-120000-perfect-dev"
    info = _json(run_dir / "run.json")
    assert info["commit"] == "abc123" and not info["dirty"] and info["n_cases"] == 3
    assert info["set_sha256"] == file_sha256(evals / "dev.jsonl")
    assert info["finished_at"] is not None
    metrics = _json(run_dir / "metrics.json")
    assert metrics["accuracy"]["6"]["rate"] == 1.0 and metrics["complete"]
    assert len((run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()) == 3
    out = capsys.readouterr().out
    assert run_dir.name in out and "100.0%" in out and REMINDER not in out


def test_unknown_classifier_lists_the_valid_ones(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(evals, "run", "--classifier", "nope") == 1
    err = capsys.readouterr().err
    assert "perfect" in err and "boom" in err
    assert not (evals / "runs").exists()


def test_missing_set_file_exits_2(evals: Path) -> None:
    (evals / "dev.jsonl").unlink()
    assert run(evals, "run", "--classifier", "perfect") == 2


def test_test_set_refuses_dirty_code_and_reminds_rule_9(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(evals, "run", "--classifier", "perfect", "--set", "test", git=("abc", True)) == 1
    assert not (evals / "runs").exists()
    assert "commit" in capsys.readouterr().err
    assert run(evals, "run", "--classifier", "perfect", "--set", "test") == 0
    assert REMINDER in capsys.readouterr().out
    assert (evals / "runs" / "20261209-120000-perfect-test").is_dir()


def test_dirty_code_is_allowed_on_dev_and_recorded(evals: Path) -> None:
    assert run(evals, "run", "--classifier", "perfect", git=("abc", True)) == 0
    [run_dir] = (evals / "runs").iterdir()
    assert _json(run_dir / "run.json")["dirty"] is True


def test_existing_run_id_is_refused(evals: Path) -> None:
    assert run(evals, "run", "--classifier", "perfect") == 0
    assert run(evals, "run", "--classifier", "perfect") == 1


def test_failed_cases_exit_1_and_resume_finishes_the_run(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(evals, "run", "--classifier", "boom") == 1
    run_id = "20261209-120000-boom-dev"
    err = capsys.readouterr().err
    assert f"--resume {run_id}" in err and "1 cases failed" in err
    for path in (evals / "runs").rglob("*"):
        if path.is_file():
            assert "sk-secret" not in path.read_text(encoding="utf-8")
    later = datetime(2026, 12, 9, 13, 0, 0, tzinfo=UTC)
    fixed = {"boom": _perfect()}
    assert (
        run(evals, "run", "--classifier", "boom", "--resume", run_id, classifiers=fixed, now=later)
        == 0
    )
    metrics = _json(evals / "runs" / run_id / "metrics.json")
    assert metrics["complete"] and metrics["errors"] == 0
    info = _json(evals / "runs" / run_id / "run.json")
    assert info["started_at"].startswith("2026-12-09T12:00") and info["finished_at"].startswith(
        "2026-12-09T13:00"
    )


@pytest.mark.parametrize("change", ["commit", "config", "set"])
def test_resume_refuses_changed_commit_config_or_set(
    evals: Path, capsys: pytest.CaptureFixture[str], change: str
) -> None:
    assert run(evals, "run", "--classifier", "boom") == 1
    run_id = "20261209-120000-boom-dev"
    capsys.readouterr()
    git = ("def456", False) if change == "commit" else ("abc123", False)
    classifiers: dict[str, Factory] = {"boom": _perfect({"v": "2"} if change == "config" else None)}
    if change == "set":
        with (evals / "dev.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(case("N4", "8507.60.0020").model_dump_json() + "\n")
    code = run(
        evals, "run", "--classifier", "boom", "--resume", run_id, classifiers=classifiers, git=git
    )
    assert code == 1
    assert change in capsys.readouterr().err


def test_resume_refuses_a_different_classifier_or_unknown_run(evals: Path) -> None:
    assert run(evals, "run", "--classifier", "boom") == 1
    assert run(evals, "run", "--classifier", "perfect", "--resume", "20261209-120000-boom-dev") == 1
    assert run(evals, "run", "--classifier", "perfect", "--resume", "nope") == 1


def test_report_recomputes_without_calling_the_classifier(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(evals, "run", "--classifier", "perfect") == 0
    capsys.readouterr()
    assert run(evals, "report", "20261209-120000-perfect-dev", classifiers={}) == 0
    assert "100.0%" in capsys.readouterr().out
    assert run(evals, "report", "nope") == 1


def test_compare_prints_one_row_per_level(evals: Path, capsys: pytest.CaptureFixture[str]) -> None:
    both = {"perfect": _perfect(), "abstain": CLASSIFIERS["always-abstain"]}
    assert run(evals, "run", "--classifier", "perfect", classifiers=both) == 0
    later = datetime(2026, 12, 9, 13, 0, 0, tzinfo=UTC)
    assert run(evals, "run", "--classifier", "abstain", classifiers=both, now=later) == 0
    capsys.readouterr()
    code = run(evals, "compare", "20261209-120000-perfect-dev", "20261209-130000-abstain-dev")
    assert code == 0
    out = capsys.readouterr().out
    assert all(f"{level}-digit" in out for level in (4, 6, 8)) and REMINDER not in out
    assert "-100.0pp" in out  # B (abstain) loses every in-scope case A gets right


def test_compare_refuses_different_sets_and_reminds_rule_9_on_test(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(evals, "run", "--classifier", "perfect") == 0
    assert run(evals, "run", "--classifier", "perfect", "--set", "test") == 0
    later = datetime(2026, 12, 9, 13, 0, 0, tzinfo=UTC)
    assert run(evals, "run", "--classifier", "boom", "--set", "test", now=later) == 0
    capsys.readouterr()
    dev, test = "20261209-120000-perfect-dev", "20261209-120000-perfect-test"
    assert run(evals, "compare", dev, test) == 1
    assert run(evals, "compare", test, "20261209-130000-boom-test") == 0
    assert REMINDER in capsys.readouterr().out


@pytest.mark.parametrize("dirty_before", [False, True])
def test_resume_refuses_uncommitted_code(
    evals: Path, capsys: pytest.CaptureFixture[str], dirty_before: bool
) -> None:
    assert run(evals, "run", "--classifier", "boom", git=("abc123", dirty_before)) == 1
    run_id = "20261209-120000-boom-dev"
    capsys.readouterr()
    fixed = {"boom": _perfect()}
    code = run(
        evals,
        "run",
        "--classifier",
        "boom",
        "--resume",
        run_id,
        classifiers=fixed,
        git=("abc123", not dirty_before),
    )
    assert code == 1
    assert "uncommitted" in capsys.readouterr().err
    assert _json(evals / "runs" / run_id / "metrics.json")["errors"] == 1


def test_compare_refuses_an_incomplete_run(evals: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(evals, "run", "--classifier", "perfect") == 0
    later = datetime(2026, 12, 9, 13, 0, 0, tzinfo=UTC)
    assert run(evals, "run", "--classifier", "perfect", now=later) == 0
    partial = evals / "runs" / "20261209-130000-perfect-dev" / "predictions.jsonl"
    partial.write_text(partial.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
    capsys.readouterr()
    code = run(evals, "compare", "20261209-120000-perfect-dev", "20261209-130000-perfect-dev")
    assert code == 1
    err = capsys.readouterr().err
    assert "20261209-130000-perfect-dev" in err and "--resume" in err


def test_report_prints_abstain_reasons(evals: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def factory(context: FactoryContext) -> Classifier:
        def classify(text: str) -> Classification:
            return Classification(code=None, abstain_reason="out_of_scope")

        return Classifier(classify, {})

    assert run(evals, "run", "--classifier", "oos", classifiers={"oos": factory}) == 0
    out = capsys.readouterr().out
    assert "abstain reasons (out of scope): out_of_scope 1" in out
    assert "abstain reasons (in scope): out_of_scope 2" in out


def test_factory_gets_context_without_the_evaluation_dir(evals: Path) -> None:
    seen: list[FactoryContext] = []

    def factory(context: FactoryContext) -> Classifier:
        seen.append(context)
        return Classifier(lambda text: Classification(code=None), {})

    assert run(evals, "run", "--classifier", "rec", classifiers={"rec": factory}) == 0
    [ctx] = seen
    assert ctx.run_id == "20261209-120000-rec-dev" and ctx.set_name == "dev"
    assert ctx.index_exclusions == frozenset({"N000001"})
    assert ctx.data_dir == evals.parent / "data"
    assert not hasattr(ctx, "evals_dir")


def test_run_id_is_printed_before_the_first_case(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def factory(context: FactoryContext) -> Classifier:
        def classify(text: str) -> Classification:
            print("CLASSIFY")
            return Classification(code=None)

        return Classifier(classify, {})

    assert run(evals, "run", "--classifier", "loud", classifiers={"loud": factory}) == 0
    out = capsys.readouterr().out
    assert out.index("run 20261209-120000-loud-dev") < out.index("CLASSIFY")


def _closing(closed: list[str], interrupt_on: str | None = None) -> Factory:
    def factory(context: FactoryContext) -> Classifier:
        def classify(text: str) -> Classification:
            if interrupt_on and interrupt_on in text:
                raise KeyboardInterrupt
            return Classification(code=None)

        return Classifier(classify, {}, close=lambda: closed.append(context.run_id))

    return factory


def test_close_is_called_after_a_run(evals: Path) -> None:
    closed: list[str] = []
    assert run(evals, "run", "--classifier", "c", classifiers={"c": _closing(closed)}) == 0
    assert closed == ["20261209-120000-c-dev"]


def test_close_is_called_on_ctrl_c_and_the_run_resumes(evals: Path) -> None:
    closed: list[str] = []
    with pytest.raises(KeyboardInterrupt):
        run(evals, "run", "--classifier", "c", classifiers={"c": _closing(closed, "N2")})
    run_id = "20261209-120000-c-dev"
    assert closed == [run_id]
    lines = (evals / "runs" / run_id / "predictions.jsonl").read_text(encoding="utf-8")
    assert [json.loads(line)["id"] for line in lines.splitlines()] == ["N1"]
    later = datetime(2026, 12, 9, 13, 0, 0, tzinfo=UTC)
    code = run(
        evals,
        "run",
        "--classifier",
        "c",
        "--resume",
        run_id,
        classifiers={"c": _closing(closed)},
        now=later,
    )
    assert code == 0 and closed == [run_id, run_id]


def test_failing_factory_leaves_no_run_directory(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def factory(context: FactoryContext) -> Classifier:
        raise RunError("ANTHROPIC_API_KEY is not set: add it to .env")

    assert run(evals, "run", "--classifier", "llm", classifiers={"llm": factory}) == 1
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err
    assert not (evals / "runs").exists() or not any((evals / "runs").iterdir())


def test_missing_index_exclusions_exits_2(evals: Path) -> None:
    (evals / "index_exclusions.csv").unlink()
    assert run(evals, "run", "--classifier", "perfect") == 2


class FixedRetriever(BaseRetriever):
    """Returns the documents set for each case id (found in the description)."""

    by_id: dict[str, list[Document]]
    asked: list[str] = Field(default_factory=list)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        case_id = query.split()[2]
        self.asked.append(case_id)
        return self.by_id.get(case_id, [])


STORED = StoredCollection(
    name="windows__fake",
    chunking="windows",
    embedding_model="fake/model",
    dimensions=8,
    built_at=datetime(2026, 12, 15, tzinfo=UTC),
    inputs_sha256="f" * 64,
)


def _hit(code: str) -> Document:
    return Document(page_content="t", metadata={"source": "ruling", "ref": "N7", "codes": [code]})


def retrieval_run(evals: Path, retriever: BaseRetriever, *argv: str) -> int:
    def open_fake(collection: str, sources: str, k: int, search: Any = None) -> Any:
        assert collection == "windows__fake"
        return retriever, STORED, EMBEDDINGS["voyage-4-large"]

    return main(
        ["retrieval", "--collection", "windows__fake", *argv],
        data_dir=evals.parent / "data",
        evals_dir=evals,
        git=lambda: ("abc123", False),
        now=lambda: NOW,
        open_retriever=open_fake,
    )


def test_retrieval_command_writes_the_result_file(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    retriever = FixedRetriever(by_id={"N1": [_hit("8504.10.0000"), _hit("8504.40.9580")]})
    assert retrieval_run(evals, retriever, "--sources", "rulings") == 0
    assert sorted(retriever.asked) == ["N1", "N2"]  # out-of-scope N9 is never searched
    result = _json(evals / "retrieval" / "windows__fake__rulings.json")
    assert result["sources"] == "rulings" and result["k"] == 10
    assert result["inputs_sha256"] == "f" * 64 and result["commit"] == "abc123"
    assert result["set_sha256"] == file_sha256(evals / "dev.jsonl")
    assert result["metrics"]["hit_6"]["8"]["k"] == 1
    assert {c["id"]: c["rank_6"] for c in result["cases"]} == {"N1": 2, "N2": None}
    assert "hit@8" in capsys.readouterr().out


def write_result(
    evals: Path, name: str, hit8: int, set_sha: str | None = None, k: int = 10
) -> None:
    folder = evals / "retrieval"
    folder.mkdir(exist_ok=True)
    result = res(name, hit8).model_copy(
        update={"set_sha256": set_sha or file_sha256(evals / "dev.jsonl"), "k": k}
    )
    (folder / f"{name}__all.json").write_text(result.model_dump_json(), encoding="utf-8")


def test_retrieval_rank_marks_finalists(evals: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_result(evals, "a", 40)
    write_result(evals, "b", 39)
    write_result(evals, "c", 30)
    assert run(evals, "retrieval-rank") == 0
    out = capsys.readouterr().out
    assert "finalists: a (all), b (all)" in out
    assert out.index(" a ") < out.index(" b ") < out.index(" c ")


def test_retrieval_rank_refuses_results_from_another_dev_set(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_result(evals, "a", 40, set_sha="old")
    assert run(evals, "retrieval-rank") == 1
    assert "a__all.json" in capsys.readouterr().err


def test_retrieval_unreachable_database_leaks_nothing(
    evals: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "sentinel-secret-5b9e"

    def refuse(*_: Any, **__: Any) -> Any:
        raise psycopg.OperationalError(f"password={secret}")

    monkeypatch.setattr(psycopg, "connect", refuse)
    settings = Settings(_env_file=None, database_url=f"postgresql://u:{secret}@h/db")
    code = main(
        ["retrieval", "--collection", "windows__fake"],
        data_dir=evals.parent / "data",
        evals_dir=evals,
        open_retriever=partial(open_retriever, load_settings=lambda: settings),
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "database unreachable" in captured.err
    assert secret not in captured.out + captured.err


def test_report_shows_citation_lines_when_the_manifest_exists(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(evals, "run", "--classifier", "perfect") == 0
    assert "citation precision" not in capsys.readouterr().out
    manifest = evals.parent / "data" / "manifest" / "rulings.csv"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("ruling_number,tariffs\nN7,8504.40.9580\n", encoding="utf-8")
    assert run(evals, "report", "20261209-120000-perfect-dev") == 0
    out = capsys.readouterr().out
    assert "cited and supported 6-digit" in out
    assert "citation precision 6-digit" in out


def _rag(built_at: str, fail_on: str | None = None) -> Factory:
    def factory(context: FactoryContext) -> Classifier:
        assert context.collection == "windows__fake" and context.sources == "rulings"

        def classify(text: str) -> Classification:
            if fail_on and fail_on in text:
                raise ConnectionError("network down")
            code = ANSWERS[text]
            return Classification(code=HTSCode.parse(code) if code else None)

        config = {"collection": "windows__fake", "collection_built_at": built_at}
        return Classifier(classify, config)

    return factory


def test_rag_vector_needs_a_collection(evals: Path, capsys: pytest.CaptureFixture[str]) -> None:
    classifiers = {"rag-vector": _rag("2026-12-15")}
    assert run(evals, "run", "--classifier", "rag-vector", classifiers=classifiers) == 1
    assert "rag-vector needs --collection" in capsys.readouterr().err
    assert not (evals / "runs").exists()


def test_collection_is_refused_for_other_classifiers(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(evals, "run", "--classifier", "perfect", "--collection", "windows__fake") == 1
    assert (
        "--collection only applies to rag-vector, rag-api and rag-agent" in capsys.readouterr().err
    )


def test_resume_refuses_a_rebuilt_collection(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["run", "--classifier", "rag-vector", "--collection", "windows__fake"]
    argv += ["--sources", "rulings"]
    first = {"rag-vector": _rag("2026-12-15T10:00:00+00:00", fail_on="N2")}
    assert run(evals, *argv, classifiers=first) == 1
    capsys.readouterr()
    rebuilt = {"rag-vector": _rag("2026-12-16T10:00:00+00:00")}
    run_id = "20261209-120000-rag-vector-dev"
    assert run(evals, *argv, "--resume", run_id, classifiers=rebuilt) == 1
    assert "changed config" in capsys.readouterr().err


def _rag_model(fail_on: str | None = None) -> Factory:
    """A rag-vector stand-in whose config, like the real one, carries the chosen model."""

    def factory(context: FactoryContext) -> Classifier:
        def classify(text: str) -> Classification:
            if fail_on and fail_on in text:
                raise ConnectionError("network down")
            code = ANSWERS[text]
            return Classification(code=HTSCode.parse(code) if code else None)

        return Classifier(classify, {"collection": "windows__fake", "model": context.model})

    return factory


def test_cli_model_only_for_rag_vector(evals: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(evals, "run", "--classifier", "perfect", "--model", "qwen/qwen4-35b-a3b") == 1
    assert "--model only applies to rag-vector" in capsys.readouterr().err
    assert not (evals / "runs").exists()


def test_cli_unknown_model_is_refused(evals: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["run", "--classifier", "rag-vector", "--collection", "windows__fake"]
    with pytest.raises(SystemExit) as excinfo:
        run(evals, *argv, "--model", "gpt-x", classifiers={"rag-vector": _rag_model()})
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "gpt-x" in err and "qwen/qwen4-35b-a3b" in err


def test_resume_with_another_model_is_refused(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["run", "--classifier", "rag-vector", "--collection", "windows__fake"]
    first = {"rag-vector": _rag_model(fail_on="N2")}
    assert run(evals, *argv, "--model", "qwen/qwen4-35b-a3b", classifiers=first) == 1
    capsys.readouterr()
    run_id = "20261209-120000-rag-vector-dev"
    again = {"rag-vector": _rag_model()}
    other = "nvidia/nemotron-3.5-lightning-30b-a3b"
    assert run(evals, *argv, "--model", other, "--resume", run_id, classifiers=again) == 1
    assert f"run {run_id} used model qwen/qwen4-35b-a3b" in capsys.readouterr().err


def test_resume_without_model_keeps_the_runs_model(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["run", "--classifier", "rag-vector", "--collection", "windows__fake"]
    first = {"rag-vector": _rag_model(fail_on="N2")}
    assert run(evals, *argv, "--model", "qwen/qwen4-35b-a3b", classifiers=first) == 1
    run_id = "20261209-120000-rag-vector-dev"
    again = {"rag-vector": _rag_model()}
    assert run(evals, *argv, "--resume", run_id, classifiers=again) == 0
    run_json = _json(evals / "runs" / run_id / "run.json")
    assert run_json["config"]["model"] == "qwen/qwen4-35b-a3b"


class Failing(BaseRetriever):
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        raise RuntimeError("search rejected key al-LEAK-9 for postgresql://u:pw-LEAK@h/db")


def test_failed_search_refuses_without_secrets(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert retrieval_run(evals, Failing()) == 1
    err = capsys.readouterr().err
    assert "search failed on N1 (RuntimeError)" in err
    assert "LEAK" not in err
    assert not (evals / "retrieval").exists()


def variant_run(evals: Path, retriever: BaseRetriever, *argv: str) -> tuple[int, list[Any]]:
    searches: list[Any] = []

    def open_fake(collection: str, sources: str, k: int, search: Any = None) -> Any:
        searches.append(search)
        return retriever, STORED, EMBEDDINGS["voyage-4-large"]

    code = main(
        ["retrieval", "--collection", "windows__fake", *argv],
        data_dir=evals.parent / "data",
        evals_dir=evals,
        git=lambda: ("abc123", False),
        now=lambda: NOW,
        open_retriever=open_fake,
    )
    return code, searches


def test_retrieval_variant_goes_to_the_variants_folder(evals: Path) -> None:
    retriever = FixedRetriever(by_id={"N1": [_hit("8504.40.9580")]})
    code, searches = variant_run(evals, retriever, "--search", "hybrid", "--rerank", "nvidia")
    assert code == 0
    assert searches == [SearchSpec(search="hybrid", rerank="nvidia")]
    result = _json(evals / "retrieval" / "variants" / "windows__fake__all__hybrid+nvidia.json")
    assert (result["search"], result["rerank"]) == ("hybrid", "nvidia")
    assert result["rerank_model"] == "nvidia/nemotron-3.5-rerank-1b"
    assert (result["candidates"], result["rrf_k"], result["fusion_depth"]) == (30, 60, 50)
    assert not (evals / "retrieval" / "windows__fake__all.json").exists()


def test_explicit_vector_goes_to_the_variants_folder(evals: Path) -> None:
    retriever = FixedRetriever(by_id={})
    assert variant_run(evals, retriever, "--search", "vector")[0] == 0
    result = _json(evals / "retrieval" / "variants" / "windows__fake__all__vector.json")
    assert result["search"] == "vector" and result["rerank_model"] is None


def test_retrieval_vector_without_flags_keeps_the_stage6_path(evals: Path) -> None:
    code, searches = variant_run(evals, FixedRetriever(by_id={}))
    assert code == 0 and searches == [SearchSpec()]
    assert (evals / "retrieval" / "windows__fake__all.json").exists()
    assert not (evals / "retrieval" / "variants").exists()


def write_variant(
    evals: Path,
    name: str,
    hit8: int,
    *,
    commit: str = "c",
    set_sha: str | None = None,
    k: int = 10,
    inputs: str = "0" * 64,
) -> None:
    folder = evals / "retrieval" / "variants"
    folder.mkdir(parents=True, exist_ok=True)
    spec = SearchSpec.parse(name)
    result = res("windows__fake", hit8).model_copy(
        update={
            "search": spec.search,
            "rerank": spec.rerank,
            "commit": commit,
            "set_sha256": set_sha or file_sha256(evals / "dev.jsonl"),
            "k": k,
            "inputs_sha256": inputs,
        }
    )
    path = folder / f"windows__fake__all__{name}.json"
    path.write_text(result.model_dump_json(), encoding="utf-8")


def rank_variants(evals: Path) -> int:
    return run(evals, "retrieval-rank", "--variants", "--collection", "windows__fake")


def test_retrieval_rank_variants_names_the_finalist(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_variant(evals, "vector", 46)
    write_variant(evals, "hybrid", 47)
    write_variant(evals, "fts", 40)
    assert rank_variants(evals) == 0
    out = capsys.readouterr().out
    assert "finalist: hybrid" in out
    assert out.index("hybrid") < out.index("vector") < out.index("fts")


def test_retrieval_rank_variants_says_vector_stays(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_variant(evals, "vector", 46)
    write_variant(evals, "hybrid", 45)
    assert rank_variants(evals) == 0
    assert "no variant beats vector: the vector search stays" in capsys.readouterr().out


def test_retrieval_rank_variants_refuses_mixed_commits(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_variant(evals, "vector", 46, commit="c1")
    write_variant(evals, "hybrid", 47, commit="c2")
    assert rank_variants(evals) == 1
    assert "same commit" in capsys.readouterr().err


def test_retrieval_rank_variants_refuses_without_vector(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_variant(evals, "hybrid", 47)
    assert rank_variants(evals) == 1
    assert "vector" in capsys.readouterr().err


def test_retrieval_rank_variants_refuses_another_dev_set(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_variant(evals, "vector", 46, set_sha="old")
    assert rank_variants(evals) == 1
    assert "another dev set" in capsys.readouterr().err


def test_retrieval_compare_prints_moves_and_p(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_variant(evals, "vector", 46)
    write_variant(evals, "hybrid", 47)
    argv = ["retrieval-compare", "--collection", "windows__fake", "vector", "hybrid"]
    assert run(evals, *argv) == 0
    out = capsys.readouterr().out
    assert "vector -> hybrid" in out and "sign test p" in out
    assert "hit@8" in out and "hit@1" in out


def test_search_flags_are_refused_for_other_classifiers(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(evals, "run", "--classifier", "perfect", "--search", "hybrid") == 1
    assert "--search and --rerank only apply to rag-vector" in capsys.readouterr().err


def test_rag_vector_run_passes_the_search_spec(evals: Path) -> None:
    seen: list[SearchSpec] = []

    def factory(context: FactoryContext) -> Classifier:
        seen.append(context.search)
        return _perfect()(context)

    argv = ["run", "--classifier", "rag-vector", "--collection", "windows__fake"]
    argv += ["--search", "hybrid", "--rerank", "nvidia"]
    assert run(evals, *argv, classifiers={"rag-vector": factory}) == 0
    assert [s.variant for s in seen] == ["hybrid+nvidia"]


def test_failed_rerank_refuses_without_secrets(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class RerankFailing(BaseRetriever):
        def _get_relevant_documents(
            self, query: str, *, run_manager: CallbackManagerForRetrieverRun
        ) -> list[Document]:
            raise RuntimeError("Bearer nvapi-LEAK-9 rejected")

    code, _ = variant_run(evals, RerankFailing(), "--rerank", "nvidia")
    err = capsys.readouterr().err
    assert code == 1
    assert "search failed on N1 (RuntimeError)" in err
    assert "LEAK" not in err


def test_retrieval_rank_variants_refuses_a_short_k(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_variant(evals, "vector", 0, k=5)
    write_variant(evals, "hybrid", 40)
    assert rank_variants(evals) == 1
    assert "kept only 5 chunks" in capsys.readouterr().err


def test_retrieval_rank_variants_refuses_mixed_builds(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_variant(evals, "vector", 46)
    write_variant(evals, "hybrid", 47, inputs="1" * 64)
    assert rank_variants(evals) == 1
    assert "same build of the collection" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["retrieval", "run"])
def test_unlisted_variant_is_refused(
    evals: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    argv = [command, "--collection", "windows__fake", "--search", "fts", "--rerank", "voyage"]
    if command == "run":
        argv[1:1] = ["--classifier", "rag-vector"]
        code = run(evals, *argv, classifiers={"rag-vector": _perfect()})
    else:
        code = variant_run(evals, FixedRetriever(by_id={}), *argv[1:])[0]
    assert code == 1
    assert "unknown search variant fts+voyage" in capsys.readouterr().err
    assert not (evals / "retrieval" / "variants").exists()


def test_test_set_refused_in_github_actions(
    evals: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ("run", "--classifier", "perfect", "--set", "test")
    assert run(evals, *argv, environ={"GITHUB_ACTIONS": "true"}) == 1
    assert "the test set never runs in CI (rule 9)" in capsys.readouterr().err
    assert not (evals / "runs").exists()


def test_dev_set_allowed_in_github_actions(evals: Path) -> None:
    assert run(evals, "run", "--classifier", "perfect", environ={"GITHUB_ACTIONS": "true"}) == 0


def test_rag_api_needs_a_collection(evals: Path, capsys: pytest.CaptureFixture[str]) -> None:
    classifiers = {"rag-api": _perfect()}
    assert run(evals, "run", "--classifier", "rag-api", classifiers=classifiers) == 1
    assert "rag-api needs --collection" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags", [("--search", "hybrid"), ("--rerank", "voyage"), ("--sources", "rulings")]
)
def test_rag_api_refuses_search_flags(
    evals: Path, capsys: pytest.CaptureFixture[str], flags: tuple[str, str]
) -> None:
    classifiers = {"rag-api": _perfect()}
    argv = ("run", "--classifier", "rag-api", "--collection", "c", *flags)
    assert run(evals, *argv, classifiers=classifiers) == 1
    err = capsys.readouterr().err
    assert "rag-api serves the chosen configuration: no --search, --rerank or --sources" in err


@pytest.mark.parametrize(
    "flags", [("--search", "hybrid"), ("--rerank", "voyage"), ("--sources", "rulings")]
)
def test_cli_refuses_search_flags_for_rag_agent(
    evals: Path, capsys: pytest.CaptureFixture[str], flags: tuple[str, str]
) -> None:
    classifiers = {"rag-agent": _perfect()}
    argv = ("run", "--classifier", "rag-agent", "--collection", "c", *flags)
    assert run(evals, *argv, classifiers=classifiers) == 1
    err = capsys.readouterr().err
    assert "rag-agent uses the chosen search: no --search, --rerank or --sources" in err
    assert not (evals / "runs").exists()


def test_rag_agent_needs_a_collection(evals: Path, capsys: pytest.CaptureFixture[str]) -> None:
    classifiers = {"rag-agent": _perfect()}
    assert run(evals, "run", "--classifier", "rag-agent", classifiers=classifiers) == 1
    assert "rag-agent needs --collection" in capsys.readouterr().err


BOTH_HIT = {"N1": [_hit("8504.40.9580")], "N2": [_hit("8518.30.2000")]}


def gate_run(
    evals: Path,
    retriever: BaseRetriever,
    *argv: str,
    stored: StoredCollection = STORED,
    environ: Mapping[str, str] | None = None,
) -> int:
    def open_fake(collection: str, sources: str, k: int, search: Any = None) -> Any:
        assert k == 10  # the baseline's k
        return retriever, stored, EMBEDDINGS["voyage-4-large"]

    return main(
        ["retrieval-gate", "--collection", "windows__fake", *argv],
        data_dir=evals.parent / "data",
        evals_dir=evals,
        git=lambda: ("abc123", False),
        now=lambda: NOW,
        open_retriever=open_fake,
        environ=environ or {},
    )


@pytest.fixture
def baseline(evals: Path) -> Path:
    assert retrieval_run(evals, FixedRetriever(by_id=BOTH_HIT)) == 0  # 2/2 at hit@8
    return evals / "retrieval" / "windows__fake__all.json"


def test_gate_passes_within_tolerance(
    evals: Path, baseline: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    one = FixedRetriever(by_id={"N1": BOTH_HIT["N1"]})
    assert gate_run(evals, one) == 0
    assert "gate: pass (1/2, baseline 2/2, tolerance 1)" in capsys.readouterr().out


def test_gate_fails_below_tolerance(
    evals: Path, baseline: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    none = FixedRetriever(by_id={})
    assert gate_run(evals, none) == 1
    assert "gate: fail (0/2, baseline 2/2, tolerance 1)" in capsys.readouterr().out
    one = FixedRetriever(by_id={"N1": BOTH_HIT["N1"]})
    assert gate_run(evals, one, "--tolerance", "0") == 1


def test_gate_refuses_rebuilt_index(
    evals: Path, baseline: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rebuilt = STORED.model_copy(update={"built_at": datetime(2026, 12, 20, tzinfo=UTC)})
    assert gate_run(evals, FixedRetriever(by_id=BOTH_HIT), stored=rebuilt) == 2
    assert "the index was rebuilt since the baseline" in capsys.readouterr().err


def test_gate_needs_baseline(evals: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert gate_run(evals, FixedRetriever(by_id=BOTH_HIT)) == 2
    assert "no baseline for windows__fake (all): run evaluation retrieval first" in (
        capsys.readouterr().err
    )


def test_gate_writes_step_summary(evals: Path, baseline: Path, tmp_path: Path) -> None:
    summary = tmp_path / "summary.md"
    summary.write_text("earlier\n", encoding="utf-8")
    environ = {"GITHUB_STEP_SUMMARY": str(summary)}
    assert gate_run(evals, FixedRetriever(by_id=BOTH_HIT), environ=environ) == 0
    text = summary.read_text(encoding="utf-8")
    assert text.startswith("earlier\n") and "gate: pass (2/2, baseline 2/2, tolerance 1)" in text


def test_gate_writes_no_files(evals: Path, baseline: Path) -> None:
    before = sorted(p.relative_to(evals) for p in evals.rglob("*"))
    assert gate_run(evals, FixedRetriever(by_id=BOTH_HIT)) == 0
    assert sorted(p.relative_to(evals) for p in evals.rglob("*")) == before


class LeakyFailing(BaseRetriever):
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        raise RuntimeError("connection to postgres:pg-LEAK-7@host failed")


def test_gate_search_failure_hides_message(
    evals: Path, baseline: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert gate_run(evals, LeakyFailing()) == 1
    out = capsys.readouterr()
    assert "RuntimeError" in out.err and "LEAK" not in out.out + out.err


def test_report_prints_process_lines() -> None:
    from tariff_classifier.evaluation.cli import _table
    from tariff_classifier.evaluation.scoring import score

    from .cases import case, pred

    cases = [case("N1", "8516.50.0060")]
    plain = score(cases, {"N1": pred("N1", "8516.50.0060")})
    assert "process:" not in _table(plain)
    steps = ("model", "search", "hts_lookup:851650", "model")
    with_steps = score(cases, {"N1": pred("N1", "8516.50.0060", steps=steps)})
    text = _table(with_steps)
    assert any(line.startswith("process: searched") for line in text.splitlines())
    assert "tool use: search 1, hts_lookup 1" in text


def test_report_prints_tokens_only_when_present() -> None:
    from tariff_classifier.evaluation.cli import _table
    from tariff_classifier.evaluation.scoring import score

    from .cases import case, pred

    cases = [case("N1", "8516.50.0060"), case("N2", "8516.50.0060")]
    plain = score(cases, {k: pred(k, "8516.50.0060") for k in ("N1", "N2")})
    assert "tokens per question" not in _table(plain)
    counted = {
        "N1": pred("N1", "8516.50.0060").model_copy(
            update={"input_tokens": 100, "output_tokens": 10}
        ),
        "N2": pred("N2", "8516.50.0060").model_copy(
            update={"input_tokens": 300, "output_tokens": 30}
        ),
    }
    assert "tokens per question: input mean 200, output mean 20" in _table(score(cases, counted))
