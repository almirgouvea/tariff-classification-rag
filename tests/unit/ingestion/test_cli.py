import csv
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.embeddings import Embeddings
from pydantic import SecretStr

from tariff_classifier.config import Settings
from tariff_classifier.db import DatabaseUnhealthyError, ExtensionMissingError
from tariff_classifier.ingestion import cli
from tariff_classifier.ingestion.cli import main
from tariff_classifier.ingestion.corpus import DocumentDraft
from tariff_classifier.ingestion.embedding import EMBEDDINGS, EmbeddingSpec, embed_texts
from tariff_classifier.ingestion.store import CollectionInfo
from tests.unit.ingestion.fakes import HashEmbedding
from tests.unit.ingestion.letters import DEFAULT_DESCRIPTION, letter
from tests.unit.ingestion.test_corpus import COLUMNS, row
from tests.unit.ingestion.test_hts_lines import ROWS

COLLECTION = "sections__nemotron-3.5-embed-1b"
SECRET = "LEAK" + "PASS"
NUMBERS = ("N300001", "N300002")


def make_data(root: Path, *, excluded: Sequence[str] = ()) -> tuple[Path, Path]:
    data, evals = root / "data", root / "evals"
    (data / "manifest").mkdir(parents=True)
    (data / "raw" / "hts").mkdir(parents=True)
    (data / "raw" / "cross").mkdir(parents=True)
    evals.mkdir()
    with (data / "manifest" / "rulings.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(row(number) for number in NUMBERS)
    for number in NUMBERS:
        envelope = {
            "fetched_at": "2026-12-01T00:00:00+00:00",
            "source_url": f"https://rulings.cbp.gov/api/ruling/{number}",
            "found_via": "seed",
            "depth": 0,
            "response": {"rulingNumber": number, "text": letter(sep="\r\r")},
        }
        (data / "raw" / "cross" / f"{number}.json").write_text(
            json.dumps(envelope), encoding="utf-8"
        )
    (data / "raw" / "hts" / "2026HTSRev23_ch85.json").write_text(json.dumps(ROWS), encoding="utf-8")
    with (evals / "index_exclusions.csv").open("w", encoding="utf-8", newline="") as handle:
        handle.write("ruling_number,reason\n")
        for number in excluded:
            handle.write(f"{number},test_set\n")
    return data, evals


def boom(*_: Any) -> Any:
    raise AssertionError("must not be called")


def settings(**values: Any) -> Settings:
    base: dict[str, Any] = {
        "database_url": "postgresql://user:pw@localhost/db",
        "nvidia_api_key": SecretStr("nvapi-test"),
    }
    base.update(values)
    return Settings(_env_file=None, **base)


def fake_embeddings(_spec: EmbeddingSpec, _settings: Settings) -> Embeddings:
    return HashEmbedding(2048)


Written = tuple[
    str, CollectionInfo, Sequence[DocumentDraft], Sequence[Sequence[float]], frozenset[str]
]


def run_build(
    data: Path, evals: Path, written: list[Written], argv: Sequence[str] = ("build",)
) -> int:
    def write(*args: Any) -> None:
        written.append(args)

    return main(
        list(argv),
        data_dir=data,
        evals_dir=evals,
        load_settings=settings,
        make_embeddings=fake_embeddings,
        write=write,
        health=lambda _url: "0.8.0",
        now=lambda: datetime(2026, 12, 15, tzinfo=UTC),
    )


def test_dry_run_writes_the_review_and_touches_nothing(tmp_path: Path) -> None:
    data, evals = make_data(tmp_path)
    code = main(
        ["build", "--dry-run"],
        data_dir=data,
        evals_dir=evals,
        load_settings=boom,
        make_embeddings=boom,
        write=boom,
        health=boom,
    )
    assert code == 0
    assert (data / "raw" / "ingestion" / f"{COLLECTION}_sample.md").exists()
    refused = data / "raw" / "ingestion" / f"{COLLECTION}_refused.csv"
    assert refused.read_text(encoding="utf-8").splitlines()[0] == "number,kind,snippet"
    assert not list((data / "manifest").glob("index_*.json"))


def test_missing_exclusions_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data, evals = make_data(tmp_path)
    (evals / "index_exclusions.csv").unlink()
    assert main(["build", "--dry-run"], data_dir=data, evals_dir=evals) == 2
    assert "index exclusions not found" in capsys.readouterr().err


def test_build_embeds_writes_and_records_a_manifest_without_text(tmp_path: Path) -> None:
    data, evals = make_data(tmp_path)
    written: list[Written] = []
    assert run_build(data, evals, written) == 0
    assert len(written) == 1
    _, info, documents, vectors, _ = written[0]
    assert info.name == COLLECTION and info.dimensions == 2048
    assert len(vectors) == sum(len(d.chunks) for d in documents)
    manifest = (data / "manifest" / f"index_{COLLECTION}.json").read_text(encoding="utf-8")
    record = json.loads(manifest)
    assert record["dimensions"] == 2048 and record["cost_usd"] == 0.0
    assert record["counts"]["rulings_indexed"] == 2
    assert record["rulings"] == list(NUMBERS)
    assert record["inputs_sha256"] == info.inputs_sha256
    assert DEFAULT_DESCRIPTION[:40] not in manifest  # no chunk text


def test_excluded_ruling_never_reaches_write(tmp_path: Path) -> None:
    data, evals = make_data(tmp_path, excluded=["N300002"])
    written: list[Written] = []
    assert run_build(data, evals, written) == 0
    _, _, documents, _, excluded = written[0]
    assert "N300002" in excluded
    assert all(d.ref != "N300002" for d in documents)


def test_cost_above_zero_asks_and_no_stops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = EMBEDDINGS["nemotron-3.5-embed-1b"]
    monkeypatch.setitem(
        EMBEDDINGS, "nemotron-3.5-embed-1b", spec.model_copy(update={"price_per_mtok": 1.0})
    )
    data, evals = make_data(tmp_path)
    asked: list[str] = []

    def refuse(prompt: str) -> bool:
        asked.append(prompt)
        return False

    code = main(
        ["build"],
        data_dir=data,
        evals_dir=evals,
        load_settings=boom,
        make_embeddings=boom,
        write=boom,
        health=boom,
        confirm=refuse,
    )
    assert code == 1 and len(asked) == 1


def test_unreachable_database_leaks_no_secret(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data, evals = make_data(tmp_path)

    def unhealthy(_url: str) -> str:
        raise DatabaseUnhealthyError("cannot connect")

    code = main(
        ["build", "--yes"],
        data_dir=data,
        evals_dir=evals,
        load_settings=lambda: settings(
            database_url=f"postgresql://u:{SECRET}@x@host/db",
            nvidia_api_key=SecretStr(f"nvapi-{SECRET}"),
        ),
        make_embeddings=boom,
        write=boom,
        health=unhealthy,
    )
    out = capsys.readouterr()
    assert code == 1
    assert "database unreachable" in out.err
    assert SECRET not in out.out + out.err


def test_missing_settings_name_fields_without_values(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    data, evals = make_data(tmp_path)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("NVIDIA_API_KEY", f"nvapi-{SECRET}")

    code = main(
        ["build"],
        data_dir=data,
        evals_dir=evals,
        load_settings=lambda: Settings(_env_file=None),
        make_embeddings=boom,
        write=boom,
        health=boom,
    )
    out = capsys.readouterr()
    assert code == 1
    assert "DATABASE_URL" in out.err
    assert SECRET not in out.out + out.err


def test_database_error_during_write_leaks_no_secret(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import psycopg

    data, evals = make_data(tmp_path)

    def failing_write(*_: Any) -> None:
        raise psycopg.OperationalError(f"connection to server at host failed: password {SECRET}")

    code = main(
        ["build"],
        data_dir=data,
        evals_dir=evals,
        load_settings=settings,
        make_embeddings=fake_embeddings,
        write=failing_write,
        health=lambda _url: "0.8.0",
    )
    out = capsys.readouterr()
    assert code == 1
    assert "OperationalError" in out.err
    assert SECRET not in out.out + out.err


def test_missing_pgvector_says_how_to_enable_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data, evals = make_data(tmp_path)

    def no_vector(_url: str) -> str:
        raise ExtensionMissingError("pgvector extension not installed")

    code = main(
        ["build", "--yes"],
        data_dir=data,
        evals_dir=evals,
        load_settings=settings,
        make_embeddings=boom,
        write=boom,
        health=no_vector,
    )
    err = capsys.readouterr().err
    assert code == 1
    assert "enable the vector extension" in err
    assert "database unreachable" not in err


def test_build_embeds_with_the_pace_of_the_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = EMBEDDINGS["nemotron-3.5-embed-1b"]
    monkeypatch.setitem(
        EMBEDDINGS,
        "nemotron-3.5-embed-1b",
        spec.model_copy(update={"batch_size": 2, "pause_s": 0.5}),
    )
    seen: dict[str, Any] = {}
    original = embed_texts

    def recording(embeddings: Embeddings, texts: Sequence[str], **kwargs: Any) -> Any:
        seen.update(kwargs)
        return original(embeddings, texts, **{**kwargs, "pause_s": 0.0})

    monkeypatch.setattr(cli, "embed_texts", recording)
    data, evals = make_data(tmp_path)
    assert run_build(data, evals, []) == 0
    assert seen["batch_size"] == 2 and seen["pause_s"] == 0.5


def test_apply_schema_prints_counts_per_collection(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        ["apply-schema", "--yes"],
        data_dir=tmp_path,
        evals_dir=tmp_path,
        load_settings=settings,
        migrate=lambda _url: {"sections__voyage-4-large": (1633, 1633)},
        confirm=boom,
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "sections__voyage-4-large: 1633/1633 chunks searchable by text" in out


def test_apply_schema_asks_first(tmp_path: Path) -> None:
    code = main(
        ["apply-schema"],
        data_dir=tmp_path,
        evals_dir=tmp_path,
        load_settings=settings,
        migrate=boom,
        confirm=lambda _prompt: False,
    )
    assert code == 1


def test_apply_schema_database_error_leaks_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import psycopg

    def failing(_url: str) -> dict[str, tuple[int, int]]:
        raise psycopg.OperationalError(f"connection failed: password={SECRET}")

    code = main(
        ["apply-schema", "--yes"],
        data_dir=tmp_path,
        evals_dir=tmp_path,
        load_settings=settings,
        migrate=failing,
    )
    out = capsys.readouterr()
    assert code == 1
    assert "OperationalError" in out.err
    assert SECRET not in out.out + out.err


READER_PW = "reader-pw-123"


def test_create_reader_prints_the_tables_granted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[str] = []

    def create(url: str, password: SecretStr) -> int:
        seen.append(password.get_secret_value())
        return 3

    code = main(
        ["create-reader", "--yes"],
        data_dir=tmp_path,
        evals_dir=tmp_path,
        load_settings=lambda: settings(reader_db_password=SecretStr(READER_PW)),
        create_reader=create,
        confirm=boom,
    )
    out = capsys.readouterr()
    assert code == 0 and seen == [READER_PW]
    assert "role classifier_reader ready: SELECT on 3 tables in rag" in out.out
    assert READER_PW not in out.out + out.err


def test_create_reader_asks_before_writing(tmp_path: Path) -> None:
    code = main(
        ["create-reader"],
        data_dir=tmp_path,
        evals_dir=tmp_path,
        load_settings=lambda: settings(reader_db_password=SecretStr(READER_PW)),
        create_reader=boom,
        confirm=lambda _prompt: False,
    )
    assert code == 1


def test_create_reader_needs_password(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        ["create-reader", "--yes"],
        data_dir=tmp_path,
        evals_dir=tmp_path,
        load_settings=settings,
        create_reader=boom,
    )
    assert code == 2
    assert "READER_DB_PASSWORD is not set: add it to .env" in capsys.readouterr().err


def test_create_reader_error_hides_password_and_url(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import psycopg

    def failing(url: str, password: SecretStr) -> int:
        raise psycopg.OperationalError(f"failed for {READER_PW} at postgres:{SECRET}@host")

    code = main(
        ["create-reader", "--yes"],
        data_dir=tmp_path,
        evals_dir=tmp_path,
        load_settings=lambda: settings(reader_db_password=SecretStr(READER_PW)),
        create_reader=failing,
    )
    out = capsys.readouterr()
    assert code == 1
    assert "database error (OperationalError)" in out.err
    assert READER_PW not in out.out + out.err and SECRET not in out.out + out.err
