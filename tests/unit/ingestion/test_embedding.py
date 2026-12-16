import traceback

import pytest
from langchain_core.embeddings import Embeddings

from tariff_classifier.ingestion.embedding import (
    embed_texts,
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


SENTINEL = "sentinel-secret-6f1d"
