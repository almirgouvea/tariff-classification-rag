"""The service end to end on the compose database, through the read-only role (no keys).

The model and the embeddings are fakes (rule 6); the pool, the role, the read-only check, the
search SQL and the HTTP layer are real.
"""

import json
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from psycopg import conninfo
from pydantic import BaseModel, SecretStr

from tariff_classifier.api.app import create_app
from tariff_classifier.api.service import load_service
from tariff_classifier.assembly import build_rag_classifier
from tariff_classifier.config import ProviderSettings, ServiceSettings
from tariff_classifier.embeddings import EmbeddingSpec
from tariff_classifier.errors import ConfigurationError
from tariff_classifier.ingestion.store import (
    READER_ROLE,
    CollectionInfo,
    apply_schema,
    create_reader_role,
    rebuild_collection,
)
from tariff_classifier.rag.answer import RagAnswer
from tests.integration.test_retrieval import hts, ruling
from tests.unit.ingestion.fakes import HashEmbedding

pytestmark = pytest.mark.integration

COLLECTION = "api_test__voyage-4-large"
PASSWORD = "reader-local-only"
DIMS = 2048
DOCS = (
    ruling("N300001", "8504.40.9580", "A charger for laptops converts AC to DC."),
    hts("8504.40.95", "HTS 8504.40.95: Static converters > Other"),
)


def reader_url(admin_url: str) -> str:
    params = conninfo.conninfo_to_dict(admin_url)
    params.update(user=READER_ROLE, password=PASSWORD)
    return conninfo.make_conninfo(**{k: str(v) for k, v in params.items() if v is not None})


@pytest.fixture(scope="module")
def reader(database_url: str) -> Iterator[str]:
    from datetime import UTC, datetime

    with psycopg.connect(database_url, autocommit=True) as conn:
        apply_schema(conn)
        texts = [c.text for d in DOCS for c in d.chunks]
        info = CollectionInfo(
            name=COLLECTION,
            chunking="sections",
            embedding_model="voyage-4-large",
            dimensions=DIMS,
            built_at=datetime(2026, 12, 15, tzinfo=UTC),
            inputs_sha256="0" * 64,
        )
        rebuild_collection(
            conn, info, DOCS, HashEmbedding(DIMS).embed_documents(texts), frozenset()
        )
        create_reader_role(conn, SecretStr(PASSWORD))
    yield reader_url(database_url)


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "raw" / "hts"
    folder.mkdir(parents=True)
    rows = [
        {"htsno": "8504", "indent": "0", "description": "Electrical transformers", "general": ""},
        {"htsno": "8504.40.95", "indent": "1", "description": "Other", "general": "Free"},
    ]
    (folder / "2026HTSRev23_ch85.json").write_text(json.dumps(rows), encoding="utf-8")
    return tmp_path


def fake_model(key: SecretStr, schema: type[BaseModel]) -> Any:
    parsed = RagAnswer(code="8504.40.95", rationale="A converter.", cited_rulings=["N300001"])
    raw = AIMessage(
        content="",
        usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
        response_metadata={"stop_reason": "end_turn"},
    )

    def answer(messages: list[BaseMessage], config: RunnableConfig) -> dict[str, Any]:
        return {"raw": raw, "parsed": parsed, "parsing_error": None}

    return RunnableLambda(answer)


def fake_embeddings(spec: EmbeddingSpec, settings: ProviderSettings) -> HashEmbedding:
    return HashEmbedding(DIMS)


def settings(url: str) -> ServiceSettings:
    return ServiceSettings(
        _env_file=None,
        reader_database_url=SecretStr(url),
        service_collection=COLLECTION,
        anthropic_api_key=SecretStr("sk-ant-fake"),
    )


BUILD = partial(build_rag_classifier, build_model=fake_model, make_embeddings=fake_embeddings)


def test_classify_end_to_end_through_reader_role(reader: str, data_dir: Path) -> None:
    app = create_app(lambda: load_service(settings(reader), data_dir, build=BUILD))
    with TestClient(app) as client:
        response = client.post("/classify", json={"description": "a laptop charger"})
    assert response.status_code == 200
    body = response.json()
    assert body["code"] == "8504.40.95"
    assert body["hts"] == {"description": "Electrical transformers > Other", "general_rate": "Free"}
    [citation] = body["citations"]
    assert citation["ruling"] == "N300001"
    assert citation["passages"] == ["A charger for laptops converts AC to DC."]


def test_health_reads_collection_through_reader(reader: str, data_dir: Path) -> None:
    app = create_app(lambda: load_service(settings(reader), data_dir, build=BUILD))
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["collection"] == COLLECTION


def test_service_refuses_superuser_url(database_url: str, reader: str, data_dir: Path) -> None:
    with pytest.raises(ConfigurationError, match="needs a read-only database role"):
        load_service(settings(database_url), data_dir, build=BUILD)
