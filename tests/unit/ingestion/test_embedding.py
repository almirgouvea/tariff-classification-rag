import traceback
from typing import Any

import pytest
from langchain_core.embeddings import Embeddings
from pydantic import SecretStr

from tariff_classifier.config import Settings
from tariff_classifier.ingestion import embedding
from tariff_classifier.ingestion.embedding import (
    EMBEDDINGS,
    build_embeddings,
    embed_texts,
    estimated_cost_usd,
)
from tariff_classifier.ingestion.errors import IngestError

DB_URL = "postgresql://user:pass@localhost:5432/customs"


class Flaky(Embeddings):
    """Fails `failures` times, then returns vectors of size `size`."""

    def __init__(self, *, failures: int, size: int, message: str = "boom") -> None:
        self.failures = failures
        self.size = size
        self.message = message
        self.batches: list[int] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.failures > 0:
            self.failures -= 1
            raise RuntimeError(self.message)
        self.batches.append(len(texts))
        return [[0.5] * self.size for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def no_sleep(_: float) -> None:
    return None


def test_the_nvidia_model_is_registered() -> None:
    spec = EMBEDDINGS["nemotron-3.5-embed-1b"]
    assert spec.model_id == "nvidia/nemotron-3.5-embed-1b"
    assert spec.dimensions == 2048
    assert spec.price_per_mtok == 0.0
    assert spec.checked_on == "2026-12-15"
    assert estimated_cost_usd(spec, 1_000_000) == 0.0


def test_texts_are_embedded_in_batches_with_a_pause() -> None:
    fake = Flaky(failures=0, size=4)
    pauses: list[float] = []
    vectors = embed_texts(
        fake, [f"t{i}" for i in range(5)], dimensions=4, batch_size=2, sleep=pauses.append
    )
    assert len(vectors) == 5
    assert fake.batches == [2, 2, 1]
    assert pauses == [1.6, 1.6]


def test_transient_failures_are_retried() -> None:
    waits: list[float] = []
    fake = Flaky(failures=2, size=4)
    assert len(embed_texts(fake, ["a"], dimensions=4, sleep=waits.append)) == 1
    assert waits == [2, 4]


def test_persistent_failure_leaks_no_secret() -> None:
    secret = "nvapi-" + "LEAK"
    fake = Flaky(failures=99, size=4, message=f"401 for key {secret}")
    with pytest.raises(IngestError) as excinfo:
        embed_texts(fake, ["a"], dimensions=4, sleep=no_sleep)
    assert secret not in "".join(traceback.format_exception(excinfo.value))
    assert "RuntimeError" in str(excinfo.value)


def test_wrong_dimension_is_refused() -> None:
    with pytest.raises(IngestError, match="dimension"):
        embed_texts(Flaky(failures=0, size=3), ["a"], dimensions=4, sleep=no_sleep)


def test_missing_key_is_reported() -> None:
    settings = Settings(_env_file=None, database_url=DB_URL)
    with pytest.raises(IngestError, match="NVIDIA_API_KEY is not set"):
        build_embeddings(EMBEDDINGS["nemotron-3.5-embed-1b"], settings)


def test_builds_nvidia_embeddings_with_model_and_no_truncation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_nvidia(**kwargs: Any) -> Embeddings:
        captured.update(kwargs)
        return Flaky(failures=0, size=2048)

    monkeypatch.setattr(embedding, "NVIDIAEmbeddings", fake_nvidia)
    settings = Settings(
        _env_file=None,
        database_url=DB_URL,
        nvidia_api_key=SecretStr("nvapi-x"),
    )
    build_embeddings(EMBEDDINGS["nemotron-3.5-embed-1b"], settings)
    assert captured["model"] == "nvidia/nemotron-3.5-embed-1b"
    assert captured["truncate"] == "NONE"
    assert captured["api_key"] == "nvapi-x"
