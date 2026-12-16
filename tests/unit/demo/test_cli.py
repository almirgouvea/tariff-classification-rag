"""The demo command: recording needs confirmation, and failures are one line without secrets."""

import json
from pathlib import Path

import pytest
from pydantic import SecretStr

from tariff_classifier.api.service import Service
from tariff_classifier.config import ServiceSettings
from tariff_classifier.demo.cli import main
from tariff_classifier.rag.vector_rag import RagResult
from tests.unit.api.fakes import fake_service, rag_result

SETTINGS = ServiceSettings(_env_file=None, reader_database_url=SecretStr("postgresql://x"))


def test_record_needs_confirmation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    called: list[str] = []

    def answer(description: str, config: object) -> RagResult:
        called.append(description)
        return rag_result()

    service = fake_service(answer=answer)

    rc = main(
        ["record"],
        demo_dir=tmp_path,
        load_settings=lambda: SETTINGS,
        load=lambda s, d, **k: service,
        confirm=lambda prompt: False,
    )
    assert rc == 0 and called == [] and not (tmp_path / "answers.json").exists()


def test_record_errors_are_one_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def load(settings: ServiceSettings, data_dir: Path, **kwargs: object) -> Service:
        raise RuntimeError("sk-ant-SECRET")

    rc = main(["record", "--yes"], demo_dir=tmp_path, load_settings=lambda: SETTINGS, load=load)
    out, err = capsys.readouterr()
    assert rc == 1 and out == "" and err == "error: recording failed (RuntimeError)\n"


def test_one_failure_writes_nothing(tmp_path: Path) -> None:
    (tmp_path / "answers.json").write_bytes(b"old answers\n")
    examples = tmp_path / "examples.json"
    examples.write_text(
        json.dumps([{"id": "N359659", "title": "a"}, {"id": "N359480", "title": "b"}])
    )
    calls: list[str] = []

    def answer(description: str, config: object) -> RagResult:
        calls.append(description)
        if len(calls) == 2:
            raise RuntimeError("provider down")
        return rag_result()

    closed: list[bool] = []
    service = fake_service(answer=answer)
    object.__setattr__(service, "close", lambda: closed.append(True))
    rc = main(
        ["record", "--yes"],
        demo_dir=tmp_path,
        examples_path=examples,
        load_settings=lambda: SETTINGS,
        load=lambda s, d, **k: service,
    )
    assert rc == 1 and len(calls) == 2 and closed == [True]
    assert (tmp_path / "answers.json").read_bytes() == b"old answers\n"


def test_build_without_answers_fails_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(["build"], demo_dir=tmp_path, site_dir=tmp_path / "site")
    out, err = capsys.readouterr()
    assert rc == 1 and out == "" and len(err.strip().splitlines()) == 1
    assert err.startswith("error: cannot build the demo page (")
    assert not (tmp_path / "site" / "index.html").exists()


def test_build_writes_the_page(tmp_path: Path) -> None:
    from tests.unit.demo.test_site import recording

    (tmp_path / "answers.json").write_text(recording().model_dump_json(), encoding="utf-8")
    rc = main(["build"], demo_dir=tmp_path, site_dir=tmp_path / "site")
    assert rc == 0
    assert "<!DOCTYPE html>" in (tmp_path / "site" / "index.html").read_text("utf-8")


def test_build_refuses_a_match_that_disagrees(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.unit.demo.test_site import recording

    data = json.loads(recording().model_dump_json())
    data["answers"][0]["answer"]["code"] = "9999.99.9999"
    (tmp_path / "answers.json").write_text(json.dumps(data), encoding="utf-8")
    rc = main(["build"], demo_dir=tmp_path, site_dir=tmp_path / "site")
    assert rc == 1 and capsys.readouterr().err.startswith("error: cannot build the demo page (")
    assert not (tmp_path / "site").exists()
