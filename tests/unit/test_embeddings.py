"""Embedding models as specified for the index and for queries (tariff_classifier.embeddings)."""

import traceback
from typing import Any

import pytest
from langchain_core.embeddings import Embeddings
from langchain_voyageai import VoyageAIEmbeddings
from pydantic import SecretStr

from tariff_classifier import embeddings
from tariff_classifier.config import Settings
from tariff_classifier.embeddings import EMBEDDINGS, build_embeddings, spec_for_model_id
from tariff_classifier.errors import ConfigurationError
from tariff_classifier.ingestion import embedding as ingestion_embedding
from tariff_classifier.ingestion.embedding import estimated_cost_usd

DB_URL = "postgresql://user:pass@localhost:5432/customs"
SENTINEL = "sentinel-secret-6f1d"


class Fixed(Embeddings):
    def __init__(self, size: int) -> None:
        self.size = size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.5] * self.size for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.5] * self.size


def test_ingestion_reexports_the_same_objects() -> None:
    assert ingestion_embedding.build_embeddings is build_embeddings
    assert ingestion_embedding.EMBEDDINGS is EMBEDDINGS
    assert ingestion_embedding.spec_for_model_id is spec_for_model_id


def test_the_nvidia_model_is_registered() -> None:
    spec = EMBEDDINGS["nemotron-3.5-embed-1b"]
    assert spec.model_id == "nvidia/nemotron-3.5-embed-1b"
    assert spec.dimensions == 2048
    assert spec.price_per_mtok == 0.0
    assert spec.checked_on == "2026-12-15"
    assert estimated_cost_usd(spec, 1_000_000) == 0.0


def test_missing_key_is_reported() -> None:
    settings = Settings(_env_file=None, database_url=DB_URL)
    with pytest.raises(ConfigurationError, match="NVIDIA_API_KEY is not set"):
        build_embeddings(EMBEDDINGS["nemotron-3.5-embed-1b"], settings)


def test_builds_nvidia_embeddings_with_model_and_no_truncation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_nvidia(**kwargs: Any) -> Embeddings:
        captured.update(kwargs)
        return Fixed(2048)

    monkeypatch.setattr(embeddings, "NVIDIAEmbeddings", fake_nvidia)
    settings = Settings(
        _env_file=None,
        database_url=DB_URL,
        nvidia_api_key=SecretStr("nvapi-x"),
    )
    build_embeddings(EMBEDDINGS["nemotron-3.5-embed-1b"], settings)
    assert captured["model"] == "nvidia/nemotron-3.5-embed-1b"
    assert captured["truncate"] == "NONE"
    assert captured["api_key"] == "nvapi-x"


def test_voyage_spec_matches_the_design() -> None:
    spec = EMBEDDINGS["voyage-4-large"]
    assert (spec.provider, spec.model_id, spec.dimensions) == ("voyage", "voyage-4-large", 2048)
    assert spec.price_per_mtok == 0.12
    assert EMBEDDINGS["nemotron-3.5-embed-1b"].provider == "nvidia"


def test_build_embeddings_configures_voyage_for_atlas() -> None:
    settings = Settings(_env_file=None, database_url=DB_URL, voyage_api_key=SecretStr("al-test"))
    model = build_embeddings(EMBEDDINGS["voyage-4-large"], settings)
    assert isinstance(model, VoyageAIEmbeddings)
    assert model.base_url == "https://ai.mongodb.com/v1"
    assert model.output_dimension == 2048
    assert model.truncation is False
    assert model.model == "voyage-4-large"


def test_voyage_embeddings_use_configured_base_url() -> None:
    settings = Settings(
        _env_file=None,
        database_url=DB_URL,
        voyage_api_key=SecretStr("al-test"),
        voyage_base_url="https://api.voyageai.com/v1",
    )
    model = build_embeddings(EMBEDDINGS["voyage-4-large"], settings)
    assert isinstance(model, VoyageAIEmbeddings)
    assert model.base_url == "https://api.voyageai.com/v1"


def test_missing_voyage_key_is_named_without_leaking_secrets() -> None:
    settings = Settings(
        _env_file=None,
        database_url=f"postgresql://u:{SENTINEL}@h/db",
        nvidia_api_key=SecretStr(SENTINEL),
        anthropic_api_key=SecretStr(SENTINEL),
    )
    with pytest.raises(ConfigurationError, match="VOYAGE_API_KEY is not set") as info:
        build_embeddings(EMBEDDINGS["voyage-4-large"], settings)
    assert SENTINEL not in "".join(traceback.format_exception(info.value))


def test_spec_for_model_id_finds_both_and_refuses_unknown() -> None:
    assert spec_for_model_id("voyage-4-large").name == "voyage-4-large"
    assert spec_for_model_id("nvidia/nemotron-3.5-embed-1b").name == "nemotron-3.5-embed-1b"
    with pytest.raises(ConfigurationError, match="no embedding model registered for other/model"):
        spec_for_model_id("other/model")


def test_voyage_calls_time_out() -> None:
    # The library default is 600 s: a stalled provider would hold an API worker for 10 minutes.
    settings = Settings(_env_file=None, database_url=DB_URL, voyage_api_key=SecretStr("al-test"))
    model = build_embeddings(EMBEDDINGS["voyage-4-large"], settings)
    assert isinstance(model, VoyageAIEmbeddings)
    assert model._client._params["request_timeout"] == embeddings.VOYAGE_TIMEOUT_S == 30.0
    assert model._client._params["base_url"] == "https://ai.mongodb.com/v1"
