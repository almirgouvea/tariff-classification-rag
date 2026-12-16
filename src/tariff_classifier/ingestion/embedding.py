"""Embedding the index in batches, with pauses and retries.

The models themselves are specified in `tariff_classifier.embeddings` (shared with the query
side) and re-exported here. Calls go in batches with a pause between them, and a failing batch
is retried a few times. When it keeps failing, the error names only the exception class:
provider messages can echo keys.
"""

import time
from collections.abc import Callable, Sequence
from typing import Final

from langchain_core.embeddings import Embeddings

from tariff_classifier.embeddings import BATCH_SIZE as BATCH_SIZE
from tariff_classifier.embeddings import EMBEDDINGS as EMBEDDINGS
from tariff_classifier.embeddings import PAUSE_S as PAUSE_S
from tariff_classifier.embeddings import EmbeddingSpec as EmbeddingSpec
from tariff_classifier.embeddings import build_embeddings as build_embeddings
from tariff_classifier.embeddings import spec_for_model_id as spec_for_model_id
from tariff_classifier.ingestion.errors import IngestError
from tariff_classifier.providers import VOYAGE_BASE_URL as VOYAGE_BASE_URL

RETRIES: Final = 3


def estimated_cost_usd(spec: EmbeddingSpec, tokens: int) -> float:
    return tokens * spec.price_per_mtok / 1_000_000


def _embed_batch(
    embeddings: Embeddings,
    batch: list[str],
    *,
    retries: int,
    sleep: Callable[[float], None],
) -> list[list[float]]:
    for attempt in range(retries + 1):
        try:
            return embeddings.embed_documents(batch)
        except Exception as error:
            if attempt == retries:
                raise IngestError(f"embedding call failed ({type(error).__name__})") from None
            sleep(2 ** (attempt + 1))
    raise AssertionError("unreachable")


def embed_texts(
    embeddings: Embeddings,
    texts: Sequence[str],
    *,
    dimensions: int,
    batch_size: int = BATCH_SIZE,
    pause_s: float = PAUSE_S,
    retries: int = RETRIES,
    sleep: Callable[[float], None] = time.sleep,
) -> list[list[float]]:
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        if start:
            sleep(pause_s)
        batch = list(texts[start : start + batch_size])
        result = _embed_batch(embeddings, batch, retries=retries, sleep=sleep)
        if len(result) != len(batch) or any(len(vector) != dimensions for vector in result):
            raise IngestError(f"the embedding model did not return {dimensions}-dimension vectors")
        vectors.extend(result)
    return vectors
