"""Search variants: which first-stage search, and which reranker, if any.

One SearchSpec travels from the command line to the retriever, so measuring the search alone
and running the classifier compose exactly the same retriever. The default (vector search, no
reranker) is stage 6 and adds nothing to a run's recorded configuration, so stage-6 runs keep
their configuration hash.
"""

from collections.abc import Callable
from typing import Final, Literal

import psycopg
from langchain_core.documents import BaseDocumentCompressor
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import BaseModel, ConfigDict

from tariff_classifier.retrieval.fulltext import PgFullTextRetriever
from tariff_classifier.retrieval.hybrid import FUSION_DEPTH, RRF_K, HybridRetriever
from tariff_classifier.retrieval.rerank import (
    RERANK_CANDIDATES,
    RERANK_MODELS,
    RERANK_PRICES,
    Reranker,
    RerankKind,
    RerankRetriever,
)
from tariff_classifier.retrieval.vector import PgVectorRetriever, Sources

SearchKind = Literal["vector", "fts", "hybrid"]

# Simplest first: the order breaks ties between variants that score the same.
VARIANTS: Final = (
    "vector",
    "fts",
    "hybrid",
    "vector+nvidia",
    "vector+voyage",
    "hybrid+nvidia",
    "hybrid+voyage",
)


class SearchSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    search: SearchKind = "vector"
    rerank: RerankKind = "none"

    @property
    def variant(self) -> str:
        return self.search if self.rerank == "none" else f"{self.search}+{self.rerank}"

    @property
    def is_default(self) -> bool:
        return self == DEFAULT_SEARCH

    @classmethod
    def parse(cls, variant: str) -> "SearchSpec":
        if variant not in VARIANTS:
            raise ValueError(f"unknown search variant {variant}: use one of {', '.join(VARIANTS)}")
        search, _, rerank = variant.partition("+")
        return cls.model_validate({"search": search, "rerank": rerank or "none"})


DEFAULT_SEARCH: Final = SearchSpec()


def search_config(spec: SearchSpec) -> dict[str, str]:
    """What a run records about its search; nothing for the stage-6 default."""
    if spec.is_default:
        return {}
    reranked = spec.rerank != "none"
    hybrid = spec.search == "hybrid"
    return {
        "search": spec.search,
        "rerank": spec.rerank,
        "rerank_model": RERANK_MODELS[spec.rerank] if spec.rerank != "none" else "none",
        "rerank_price_per_mtok": (
            str(RERANK_PRICES[spec.rerank]) if spec.rerank != "none" else "none"
        ),
        "candidates": str(RERANK_CANDIDATES) if reranked else "none",
        "rrf_k": str(RRF_K) if hybrid else "none",
        "fusion_depth": str(FUSION_DEPTH) if hybrid else "none",
    }


def compose_retriever(
    spec: SearchSpec,
    *,
    connect: Callable[[], psycopg.Connection],
    collection: str,
    embedding_model: str,
    embeddings: Embeddings,
    sources: Sources,
    k: int,
    make_reranker: Callable[[Reranker], BaseDocumentCompressor],
) -> BaseRetriever:
    """The retriever for `spec`, returning `k` chunks."""
    first_k = RERANK_CANDIDATES if spec.rerank != "none" else k

    def vector(depth: int) -> PgVectorRetriever:
        return PgVectorRetriever(
            connect=connect,
            collection=collection,
            embedding_model=embedding_model,
            embeddings=embeddings,
            k=depth,
            sources=sources,
        )

    def fulltext(depth: int) -> PgFullTextRetriever:
        return PgFullTextRetriever(connect=connect, collection=collection, k=depth, sources=sources)

    first: BaseRetriever
    if spec.search == "vector":
        first = vector(first_k)
    elif spec.search == "fts":
        first = fulltext(first_k)
    else:
        first = HybridRetriever(
            vector=vector(FUSION_DEPTH), fulltext=fulltext(FUSION_DEPTH), k=first_k
        )
    if spec.rerank == "none":
        return first
    return RerankRetriever(base=first, reranker=make_reranker(spec.rerank), k=k)
