"""Embedding models, as used to build the index and to embed questions.

The first model is NVIDIA's `nemotron-3.5-embed-1b`, through the free trial endpoint of
build.nvidia.com: open weights, so the vectors stay valid if the trial changes, since the
same model can run elsewhere. Documents are embedded as "passage"; questions (stage 6) as
"query". (Its predecessor, `nemotron-3-embed-1b`, was retired from the endpoint on
2026-11-23; trial models come and go, which is why the model id and check date are recorded.)

The second model (stage 6) is Voyage AI's `voyage-4-large`, the provider Anthropic points to
(it has no embedding model of its own), reached through MongoDB Atlas by default
(`VOYAGE_BASE_URL` points elsewhere). It returns 2048 dimensions like Nemotron, so comparing
the two changes only the model. `truncation=False` makes a text over the model limit fail
instead of being cut silently, as with NVIDIA.

This module lives outside `ingestion/` so the query side (the service) can build the
question's embedding model without loading the ingestion package.
"""

from typing import Final, Literal

from langchain_core.embeddings import Embeddings
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from langchain_voyageai import VoyageAIEmbeddings
from pydantic import BaseModel, ConfigDict
from voyageai.client import Client as VoyageClient

from tariff_classifier.config import ProviderSettings
from tariff_classifier.errors import ConfigurationError

# Calls go in batches with a pause between them when indexing (the NVIDIA trial limit is not
# published; users report about 40 requests per minute).
BATCH_SIZE: Final = 32
PAUSE_S: Final = 1.6
# Seconds per Voyage request; the library default (600 s) would hold an API worker for 10 min.
VOYAGE_TIMEOUT_S: Final = 30.0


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
    raise ConfigurationError(f"no embedding model registered for {model_id}")


VoyageDimension = Literal[256, 512, 1024, 2048]
_VOYAGE_DIMENSIONS: Final[tuple[VoyageDimension, ...]] = (256, 512, 1024, 2048)


def _voyage_dimension(dimensions: int) -> VoyageDimension:
    for allowed in _VOYAGE_DIMENSIONS:
        if dimensions == allowed:
            return allowed
    raise ConfigurationError(
        f"Voyage models return 256, 512, 1024 or 2048 dimensions, not {dimensions}"
    )


def build_embeddings(spec: EmbeddingSpec, settings: ProviderSettings) -> Embeddings:
    if spec.provider == "voyage":
        if settings.voyage_api_key is None:
            raise ConfigurationError("VOYAGE_API_KEY is not set: add it to .env")
        voyage = VoyageAIEmbeddings(
            model=spec.model_id,
            voyage_api_key=settings.voyage_api_key,
            base_url=settings.voyage_base_url,
            output_dimension=_voyage_dimension(spec.dimensions),
            truncation=False,
            batch_size=spec.batch_size,
        )
        # The LangChain wrapper exposes no timeout, so its sync client is rebuilt with one.
        voyage._client = VoyageClient(
            api_key=settings.voyage_api_key.get_secret_value(),
            base_url=settings.voyage_base_url,
            timeout=VOYAGE_TIMEOUT_S,
        )
        return voyage
    if settings.nvidia_api_key is None:
        raise ConfigurationError("NVIDIA_API_KEY is not set: add it to .env")
    # truncate="NONE": a text over the endpoint limit fails instead of being cut silently.
    model: Embeddings = NVIDIAEmbeddings(
        model=spec.model_id,
        api_key=settings.nvidia_api_key.get_secret_value(),
        truncate="NONE",
    )
    return model
