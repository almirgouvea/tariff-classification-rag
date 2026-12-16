"""rag-api: the evaluation's questions sent through the HTTP layer, with a fake service."""

import dataclasses
import traceback
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from tariff_classifier.api.service import Service
from tariff_classifier.config import ServiceSettings
from tariff_classifier.errors import ConfigurationError
from tariff_classifier.evaluation.registry import FactoryContext, make_rag_api
from tariff_classifier.evaluation.runner import RunError
from tests.unit.api.fakes import fake_service, rag_result

CONFIG = {"model": "claude-haiku-5-5", "collection": "sections__voyage-4-large", "k": "8"}
READER = "postgresql://classifier_reader:rd-LEAK-1@localhost/db"


def settings() -> ServiceSettings:
    return ServiceSettings(
        _env_file=None,
        reader_database_url=SecretStr(READER),
        anthropic_api_key=SecretStr("sk-ant-LEAK-2"),
    )


def context(data_dir: Path, collection: str | None = "sections__voyage-4-large") -> FactoryContext:
    return FactoryContext(data_dir, frozenset(), "run-1", "dev", collection=collection)


def loader(service: Service, seen: list[Any] | None = None) -> Any:
    def load(s: ServiceSettings, data_dir: Path) -> Service:
        if seen is not None:
            seen.append((s.service_collection, data_dir))
        return service

    return load


def test_rag_api_classifies_through_http(tmp_path: Path) -> None:
    seen: list[Any] = []
    service = dataclasses.replace(fake_service(), config=CONFIG)
    classifier = make_rag_api(settings, loader(service, seen))(context(tmp_path, "c1"))
    result = classifier.classify("A wireless router for home use")
    classifier.close()
    assert seen == [("c1", tmp_path)]
    assert str(result.code) == "8517.62.00"
    assert result.cited_rulings == ("N300001",)
    assert result.cost_usd == pytest.approx(0.0007)
    assert classifier.config == {**CONFIG, "interface": "http"}


def test_rag_api_abstention_roundtrip(tmp_path: Path) -> None:
    service = fake_service(answer=lambda d, c: rag_result(code=None, reason="invalid_code"))
    classifier = make_rag_api(settings, loader(service))(context(tmp_path))
    result = classifier.classify("A wireless router for home use")
    classifier.close()
    assert result.code is None and result.abstain_reason == "invalid_code"


def test_rag_api_unavailable_raises(tmp_path: Path) -> None:
    import psycopg

    def down(description: str, config: Any) -> Any:
        raise psycopg.OperationalError("db down")

    classifier = make_rag_api(settings, loader(fake_service(answer=down)))(context(tmp_path))
    with pytest.raises(RuntimeError, match="api returned 503"):
        classifier.classify("A wireless router for home use")
    classifier.close()


def test_rag_api_needs_a_collection(tmp_path: Path) -> None:
    with pytest.raises(RunError, match="rag-api needs --collection"):
        make_rag_api(settings, loader(fake_service()))(context(tmp_path, None))


def test_rag_api_startup_error_is_a_run_error_without_secrets(tmp_path: Path) -> None:
    def failing(s: ServiceSettings, data_dir: Path) -> Service:
        raise ConfigurationError("cannot reach the database at READER_DATABASE_URL")

    with pytest.raises(RunError) as excinfo:
        make_rag_api(settings, failing)(context(tmp_path))
    text = "".join(traceback.format_exception(excinfo.value))
    assert "READER_DATABASE_URL" in text and "LEAK" not in text
