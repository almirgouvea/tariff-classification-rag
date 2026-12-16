"""Embedding models for the index, behind LangChain's `Embeddings` interface.

The first model is NVIDIA's `nemotron-3.5-embed-1b`, through the free trial endpoint of
build.nvidia.com: open weights, so the vectors stay valid if the trial changes, since the
same model can run elsewhere. Documents are embedded as "passage"; questions (stage 6) as
"query". (Its predecessor, `nemotron-3-embed-1b`, was retired from the endpoint on
2026-11-23; trial models come and go, which is why the model id and check date are recorded.)

The second model (stage 6) is Voyage AI's `voyage-4-large`, the provider Anthropic points to
(it has no embedding model of its own), reached through MongoDB Atlas. It returns 2048
dimensions like Nemotron, so comparing the two changes only the model. `truncation=False`
makes a text over the model limit fail instead of being cut silently, as with NVIDIA.

Calls go in batches with a pause between them (the trial limit is not published; users
report about 40 requests per minute), and a failing batch is retried a few times. When it
keeps failing, the error names only the exception class: provider messages can echo keys.
"""

import time
from collections.abc import Callable, Sequence
from typing import Final, Literal

from langchain_core.embeddings import Embeddings
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from langchain_voyageai import VoyageAIEmbeddings
from pydantic import BaseModel, ConfigDict

from tariff_classifier.config import ProviderSettings
from tariff_classifier.ingestion.errors import IngestError
from tariff_classifier.providers import VOYAGE_BASE_URL as VOYAGE_BASE_URL

BATCH_SIZE: Final = 32
PAUSE_S: Final = 1.6
RETRIES: Final = 3


class EmbeddingSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    model_id: str
    provider: Literal["nvidia", "voyage"]
    dimensions: int
    price_per_mtok: float
    batch_size: int
    pause_s: float
    checked_on: str


EMBEDDINGS: Final[dict[str, EmbeddingSpec]] = {
    "nemotron-3.5-embed-1b": EmbeddingSpec(
        name="nemotron-3.5-embed-1b",
        model_id="nvidia/nemotron-3.5-embed-1b",
        provider="nvidia",
        dimensions=2048,
        price_per_mtok=0.0,  # free trial endpoint
        batch_size=BATCH_SIZE,
        pause_s=PAUSE_S,
        checked_on="2026-12-15",
    ),
    "voyage-4-large": EmbeddingSpec(
        name="voyage-4-large",
        model_id="voyage-4-large",
        provider="voyage",
        dimensions=2048,
        price_per_mtok=0.12,  # list price; the first 200M tokens per account are free
        # Measured 2026-12-15: three 64-chunk batches (~20K tokens each) back to back, no 429.
        # Without a payment method on the account the limit is 3 RPM / 10K TPM: too slow.
        batch_size=64,
        pause_s=1.0,
        checked_on="2026-12-15",
    ),
}


def spec_for_model_id(model_id: str) -> EmbeddingSpec:
    """The registered model with this provider id (as stored in rag.collections)."""
    for spec in EMBEDDINGS.values():
        if spec.model_id == model_id:
            return spec
    raise IngestError(f"no embedding model registered for {model_id}")


VoyageDimension = Literal[256, 512, 1024, 2048]
_VOYAGE_DIMENSIONS: Final[tuple[VoyageDimension, ...]] = (256, 512, 1024, 2048)


def _voyage_dimension(dimensions: int) -> VoyageDimension:
    for allowed in _VOYAGE_DIMENSIONS:
        if dimensions == allowed:
            return allowed
    raise IngestError(f"Voyage models return 256, 512, 1024 or 2048 dimensions, not {dimensions}")


def build_embeddings(spec: EmbeddingSpec, settings: ProviderSettings) -> Embeddings:
    if spec.provider == "voyage":
        if settings.voyage_api_key is None:
            raise IngestError("VOYAGE_API_KEY is not set: add it to .env")
        voyage: Embeddings = VoyageAIEmbeddings(
            model=spec.model_id,
            voyage_api_key=settings.voyage_api_key,
            base_url=settings.voyage_base_url,
            output_dimension=_voyage_dimension(spec.dimensions),
            truncation=False,
            batch_size=spec.batch_size,
        )
        return voyage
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
