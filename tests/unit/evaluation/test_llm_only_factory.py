"""The llm-only factory with fake settings, models and Langfuse: no network (rule 6)."""

import json
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableLambda
from pydantic import SecretStr

from tariff_classifier.config import Settings
from tariff_classifier.evaluation.cli import main
from tariff_classifier.evaluation.registry import Classifier, FactoryContext, make_llm_only
from tariff_classifier.evaluation.runner import RunError
from tariff_classifier.rag import tracing
from tariff_classifier.rag.answer import LlmAnswer
from tariff_classifier.rag.llm_only import StructuredModel

from .cases import case

DB_URL = "postgresql://user:pass@localhost:5432/customs"
ANTHROPIC = "sk-ant-LEAK-1"
LANGFUSE = "sk-lf-LEAK-2"
CONFIG_KEYS = {
    "model",
    "effort",
    "max_tokens",
    "structured_output",
    "prompt_sha256",
    "hts_sha256",
    "price_input_per_mtok",
    "price_output_per_mtok",
}


def _settings(*, anthropic: str | None = ANTHROPIC, langfuse: bool = True) -> Settings:
    return Settings(
        _env_file=None,
        database_url=DB_URL,
        anthropic_api_key=SecretStr(anthropic) if anthropic else None,
        langfuse_public_key="pk-lf-1" if langfuse else None,
        langfuse_secret_key=SecretStr(LANGFUSE) if langfuse else None,
    )


def _write_hts(data_dir: Path, name: str, codes: list[str]) -> None:
    hts = data_dir / "raw" / "hts"
    hts.mkdir(parents=True, exist_ok=True)
    rows = [{"htsno": code} for code in ["8517", *codes]]
    (hts / name).write_text(json.dumps(rows), encoding="utf-8")


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    _write_hts(data, "hts_2025_basic.json", ["8517.62.00", "8517.62.00.90", "8504.40.95"])
    _write_hts(data, "2026HTSRev23_ch85.json", ["8504.40.95.80"])
    _write_hts(data, "2026HTSRev23_releases.json", ["8544.42.90.90"])  # not an HTS file
    return data


class FakeClient:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def shutdown(self) -> None:
        raise RuntimeError(f"flush failed for {LANGFUSE}")


class FakeHandler(BaseCallbackHandler):
    def __init__(self, *, public_key: str | None = None) -> None:
        self.public_key = public_key


@pytest.fixture(autouse=True)
def _no_langfuse(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tracing, "Langfuse", FakeClient)
    monkeypatch.setattr(tracing, "RedactingCallbackHandler", FakeHandler)


def _model(code_for: Callable[[str], str | None]) -> Callable[[SecretStr], StructuredModel]:
    def build(api_key: SecretStr) -> StructuredModel:
        def answer(messages: list[BaseMessage]) -> dict[str, Any]:
            text = str(messages[-1].content)
            raw = AIMessage(
                content="",
                usage_metadata={"input_tokens": 100, "output_tokens": 200, "total_tokens": 300},
            )
            code = code_for(text)
            return {
                "raw": raw,
                "parsed": LlmAnswer(code=code, rationale="r"),
                "parsing_error": None,
            }

        return RunnableLambda(answer)

    return build


def _context(data_dir: Path) -> FactoryContext:
    return FactoryContext(data_dir, frozenset(), "20261209-120000-llm-only-dev", "dev")


def _build(
    data_dir: Path, settings: Settings | None = None, code: str | None = "8517.62.0090"
) -> Classifier:
    factory = make_llm_only(lambda: settings or _settings(), _model(lambda text: code))
    return factory(_context(data_dir))


def test_config_has_exactly_the_documented_keys_and_no_secret(data_dir: Path) -> None:
    c = _build(data_dir)
    assert set(c.config) == CONFIG_KEYS | {"timeout_s", "max_retries"}
    assert (c.config["timeout_s"], c.config["max_retries"]) == ("30.0", "2")
    assert c.config["model"] == "claude-haiku-5-5" and c.config["effort"] == "medium"
    assert c.config["max_tokens"] == "4096" and c.config["structured_output"] == "json_schema"
    assert (c.config["price_input_per_mtok"], c.config["price_output_per_mtok"]) == ("0.1", "0.5")
    assert "LEAK" not in json.dumps(c.config)


def test_classifier_answers_with_cost(data_dir: Path) -> None:
    result = _build(data_dir).classify("a router")
    assert str(result.code) == "8517.62.0090"
    assert result.cost_usd == pytest.approx((100 * 0.10 + 200 * 0.50) / 1_000_000)


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("8517.62.0090", "8517.62.0090"),  # only in the 2025 basic edition
        ("8504.40.9580", "8504.40.9580"),  # only in the current release
        ("8544.42.9090", None),  # only in the releases list: not an HTS file
    ],
)
def test_valid_codes_are_the_union_of_the_hts_files(
    data_dir: Path, code: str, expected: str | None
) -> None:
    result = _build(data_dir, code=code).classify("x")
    assert (str(result.code) if result.code else None) == expected


def test_hts_hash_changes_when_a_file_changes(data_dir: Path) -> None:
    before = _build(data_dir).config["hts_sha256"]
    assert len(before) == 12
    _write_hts(data_dir, "hts_2025_basic.json", ["8517.62.00"])
    assert _build(data_dir).config["hts_sha256"] != before


def test_missing_api_key_is_a_clear_error_without_secrets(data_dir: Path) -> None:
    with pytest.raises(RunError) as excinfo:
        _build(data_dir, _settings(anthropic=None))
    assert "ANTHROPIC_API_KEY" in str(excinfo.value)
    assert "LEAK" not in "".join(traceback.format_exception(excinfo.value))


def test_invalid_settings_do_not_leak(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", LANGFUSE)
    factory = make_llm_only(lambda: Settings(_env_file=None), _model(lambda text: None))
    with pytest.raises(RunError) as excinfo:
        factory(_context(data_dir))
    assert ".env" in str(excinfo.value)
    assert "LEAK" not in "".join(traceback.format_exception(excinfo.value))


def test_missing_hts_files_refuse(tmp_path: Path) -> None:
    with pytest.raises(RunError, match="fetch-hts"):
        _build(tmp_path / "data")


def test_runs_without_langfuse_and_says_so(
    data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    c = _build(data_dir, _settings(langfuse=False))
    assert "Langfuse keys not set: running without traces" in capsys.readouterr().err
    c.close()
    assert str(c.classify("x").code) == "8517.62.0090"


def test_model_gets_the_key_and_tracing_config(data_dir: Path) -> None:
    seen: dict[str, Any] = {}

    def build(api_key: SecretStr) -> StructuredModel:
        seen["key"] = api_key.get_secret_value()

        def answer(messages: list[BaseMessage], config: Any) -> dict[str, Any]:
            seen["metadata"] = config.get("metadata")
            raw = AIMessage(content="")
            return {
                "raw": raw,
                "parsed": LlmAnswer(code=None, rationale="r"),
                "parsing_error": None,
            }

        return RunnableLambda(answer)

    make_llm_only(_settings, build)(_context(data_dir)).classify("x")
    assert seen["key"] == ANTHROPIC
    assert seen["metadata"]["langfuse_session_id"] == "20261209-120000-llm-only-dev"
    assert seen["metadata"]["langfuse_tags"] == ["llm-only", "dev"]


@pytest.fixture
def evals(tmp_path: Path) -> Path:
    evals = tmp_path / "evals"
    evals.mkdir()
    cases = [case("N1", "8517.62.0090"), case("N2", "8504.40.9580"), case("N9", None)]
    (evals / "dev.jsonl").write_text(
        "".join(c.model_dump_json() + "\n" for c in cases), encoding="utf-8"
    )
    (evals / "index_exclusions.csv").write_text("ruling_number,reason\n", encoding="utf-8")
    return evals


def _main(evals: Path, data_dir: Path, *argv: str, code_for: Callable[[str], str | None]) -> int:
    factory = make_llm_only(_settings, _model(code_for))
    return main(
        list(argv),
        data_dir=data_dir,
        evals_dir=evals,
        classifiers={"llm-only": factory},
        git=lambda: ("abc123", False),
        now=lambda: datetime(2026, 12, 9, 12, 0, 0, tzinfo=UTC),
    )


def test_close_failure_does_not_change_the_run(
    evals: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = _main(
        evals, data_dir, "run", "--classifier", "llm-only", code_for=lambda t: "8517.62.0090"
    )
    assert code == 0
    run_dir = evals / "runs" / "20261209-120000-llm-only-dev"
    assert json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["complete"]
    captured = capsys.readouterr()
    assert "Langfuse flush failed (RuntimeError)" in captured.err
    assert "LEAK" not in captured.out + captured.err
    for path in run_dir.iterdir():
        assert "LEAK" not in path.read_text(encoding="utf-8")


def test_resume_refused_after_hts_change(
    evals: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def flaky(text: str) -> str | None:
        if "N2" in text:
            raise ConnectionError("network down")
        return "8517.62.0090"

    assert _main(evals, data_dir, "run", "--classifier", "llm-only", code_for=flaky) == 1
    _write_hts(data_dir, "hts_2025_basic.json", ["8517.62.00.90"])
    capsys.readouterr()
    run_id = "20261209-120000-llm-only-dev"
    argv = ("run", "--classifier", "llm-only", "--resume", run_id)
    assert _main(evals, data_dir, *argv, code_for=lambda t: "8517.62.0090") == 1
    assert "changed config" in capsys.readouterr().err
