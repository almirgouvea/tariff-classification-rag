"""Embedding models for the index, behind LangChain's `Embeddings` interface.

The first model is NVIDIA's `nemotron-3.5-embed-1b`, through the free trial endpoint of
build.nvidia.com: open weights, so the vectors stay valid if the trial changes, since the
same model can run elsewhere. Documents are embedded as "passage"; questions (stage 6) as
"query". (Its predecessor, `nemotron-3-embed-1b`, was retired from the endpoint on
2026-11-23; trial models come and go, which is why the model id and check date are recorded.)

Calls go in batches with a pause between them (the trial limit is not published; users
report about 40 requests per minute), and a failing batch is retried a few times. When it
keeps failing, the error names only the exception class: provider messages can echo keys.
"""

import time
from collections.abc import Callable, Sequence
from typing import Final

from langchain_core.embeddings import Embeddings
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from pydantic import BaseModel, ConfigDict

from tariff_classifier.config import Settings
from tariff_classifier.ingestion.errors import IngestError

BATCH_SIZE: Final = 32
PAUSE_S: Final = 1.6
RETRIES: Final = 3


class EmbeddingSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    model_id: str
    dimensions: int
    price_per_mtok: float
    checked_on: str


EMBEDDINGS: Final[dict[str, EmbeddingSpec]] = {
    "nemotron-3.5-embed-1b": EmbeddingSpec(
        name="nemotron-3.5-embed-1b",
        model_id="nvidia/nemotron-3.5-embed-1b",
        dimensions=2048,
        price_per_mtok=0.0,  # free trial endpoint
        checked_on="2026-12-15",
    ),
}


def build_embeddings(spec: EmbeddingSpec, settings: Settings) -> Embeddings:
    if settings.nvidia_api_key is None:
        raise IngestError("NVIDIA_API_KEY is not set: add it to .env")
    # truncate="NONE": a text over the endpoint limit fails instead of being cut silently.
    model: Embeddings = NVIDIAEmbeddings(
        model=spec.model_id,
        api_key=settings.nvidia_api_key.get_secret_value(),
        truncate="NONE",
    )
    return model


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
