"""Reranking: a cross-encoder reorders the first-stage candidates for the question.

A first-stage search (vector or hybrid) returns RERANK_CANDIDATES chunks; the reranker reads
the question and each chunk together and scores how well the chunk answers it, which an
embedding of each side alone cannot do. The top k by that score are kept. 30 candidates is
three times what the evaluation looks at and keeps the cost low.

Two rerankers, both LangChain `BaseDocumentCompressor`s: NVIDIA's free trial endpoint and
Voyage through MongoDB Atlas. Neither may cut a text silently: truncation is off, so an
oversized chunk fails instead. Outputs are mapped back to the input chunks by chunk id, so a
reranker that drops metadata raises instead of turning every case into a miss.
"""

from typing import Final, Literal

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.retrievers import BaseRetriever
from langchain_nvidia_ai_endpoints import Model, NVIDIARerank, register_model
from langchain_nvidia_ai_endpoints._statics import MODEL_TABLE
from langchain_voyageai import VoyageAIRerank
from pydantic import ConfigDict

from tariff_classifier.config import Settings
from tariff_classifier.providers import VOYAGE_BASE_URL
from tariff_classifier.retrieval.errors import RetrievalError
from tariff_classifier.tokens import estimate_tokens

RerankKind = Literal["none", "nvidia", "voyage"]
Reranker = Literal["nvidia", "voyage"]

RERANK_CANDIDATES: Final = 30
RERANK_MODELS: Final[dict[Reranker, str]] = {
    "nvidia": "nvidia/nemotron-3.5-rerank-1b",
    "voyage": "rerank-3",
}
# langchain-nvidia-ai-endpoints 1.5.0 predates this model and only knows rerankers NVIDIA has
# since retired (HTTP 410), so the model's own trial endpoint is registered here.
NVIDIA_RERANK_ENDPOINT: Final = (
    "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-1b/reranking"
)
# USD per million tokens, checked 2026-12-15. NVIDIA: free trial endpoint. Voyage: list price
# (the first 200M tokens per Atlas organization are free). Tokens processed per question =
# question tokens x candidates + candidate tokens.
RERANK_PRICES: Final[dict[Reranker, float]] = {"nvidia": 0.0, "voyage": 0.05}


def build_reranker(kind: Reranker, settings: Settings) -> BaseDocumentCompressor:
    if kind == "voyage":
        if settings.voyage_api_key is None:
            raise RetrievalError("VOYAGE_API_KEY is not set: add it to .env")
        voyage: BaseDocumentCompressor = VoyageAIRerank(
            model=RERANK_MODELS["voyage"],
            voyage_api_key=settings.voyage_api_key,
            base_url=VOYAGE_BASE_URL,
            truncation=False,
        )
        return voyage
    if settings.nvidia_api_key is None:
        raise RetrievalError("NVIDIA_API_KEY is not set: add it to .env")
    if RERANK_MODELS["nvidia"] not in MODEL_TABLE:
        register_model(
            Model(
                id=RERANK_MODELS["nvidia"],
                model_type="ranking",
                client="NVIDIARerank",
                endpoint=NVIDIA_RERANK_ENDPOINT,
            )
        )
    # top_n defaults to 5: ask for every candidate, the retriever keeps k.
    nvidia: BaseDocumentCompressor = NVIDIARerank(
        model=RERANK_MODELS["nvidia"],
        api_key=settings.nvidia_api_key.get_secret_value(),
        top_n=RERANK_CANDIDATES,
        truncate="NONE",
    )
    return nvidia


class RerankRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    base: BaseRetriever
    reranker: BaseDocumentCompressor
    k: int

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        candidates = self.base.invoke(query, config={"callbacks": run_manager.get_child()})
        if not candidates:
            return []
        by_id = {int(d.metadata["chunk_id"]): (i, d) for i, d in enumerate(candidates)}
        scored: list[tuple[float, int, Document]] = []
        for output in self.reranker.compress_documents(
            candidates, query, callbacks=run_manager.get_child()
        ):
            chunk_id = output.metadata.get("chunk_id")
            if chunk_id is None or int(chunk_id) not in by_id:
                raise RetrievalError("the reranker returned a chunk without its chunk_id")
            position, original = by_id[int(chunk_id)]
            scored.append((float(output.metadata["relevance_score"]), position, original))
        scored.sort(key=lambda item: (-item[0], item[1]))
        tokens = estimate_tokens(query) * len(candidates) + sum(
            estimate_tokens(d.page_content) for d in candidates
        )
        return [
            Document(
                page_content=original.page_content,
                metadata={**original.metadata, "rerank_score": score, "rerank_tokens": tokens},
            )
            for score, _, original in scored[: self.k]
        ]
