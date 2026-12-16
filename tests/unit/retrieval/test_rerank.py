"""Reranking with a fake compressor; the real rerankers are only constructed (rule 6)."""

import traceback
from collections.abc import Sequence
from typing import Any

import pytest
from langchain_core.callbacks import CallbackManagerForRetrieverRun, Callbacks
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.retrievers import BaseRetriever
from langchain_nvidia_ai_endpoints import NVIDIARerank
from langchain_nvidia_ai_endpoints._statics import MODEL_TABLE
from langchain_voyageai import VoyageAIRerank
from pydantic import SecretStr

from tariff_classifier.config import Settings
from tariff_classifier.providers import VOYAGE_BASE_URL
from tariff_classifier.retrieval.errors import RetrievalError
from tariff_classifier.retrieval.rerank import (
    RERANK_CANDIDATES,
    RERANK_MODELS,
    RerankRetriever,
    build_reranker,
)
from tariff_classifier.tokens import estimate_tokens

LEAK = "LEAK-7"


def doc(chunk_id: int, text: str = "") -> Document:
    return Document(
        page_content=text or f"chunk {chunk_id}",
        metadata={"chunk_id": chunk_id, "ref": f"N{chunk_id}", "codes": ["8504.40.9580"]},
    )


class Fixed(BaseRetriever):
    documents: list[Document]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return self.documents


class ByScore(BaseDocumentCompressor):
    """Scores each chunk from a table; returns them in input order (the retriever sorts)."""

    scores: dict[int, float]
    drop_metadata: bool = False
    calls: int = 0

    def compress_documents(
        self, documents: Sequence[Document], query: str, callbacks: Callbacks | None = None
    ) -> Sequence[Document]:
        self.calls += 1
        out = []
        for d in documents:
            metadata: dict[str, Any] = {} if self.drop_metadata else dict(d.metadata)
            metadata["relevance_score"] = self.scores[d.metadata["chunk_id"]]
            out.append(Document(page_content=d.page_content, metadata=metadata))
        return out


def ids(documents: Sequence[Document]) -> list[int]:
    return [d.metadata["chunk_id"] for d in documents]


def test_rerank_reorders_by_score_and_cuts_to_k() -> None:
    base = Fixed(documents=[doc(1), doc(2), doc(3)])
    reranked = RerankRetriever(base=base, reranker=ByScore(scores={1: 0.1, 2: 0.9, 3: 0.5}), k=2)
    assert ids(reranked.invoke("q")) == [2, 3]


def test_rerank_keeps_metadata_and_adds_scores() -> None:
    candidates = [doc(1, "alpha charger"), doc(2, "gamma lamp with a long text")]
    reranked = RerankRetriever(
        base=Fixed(documents=candidates), reranker=ByScore(scores={1: 0.2, 2: 0.8}), k=5
    )
    query = "a desk charger"
    result = reranked.invoke(query)
    assert result[0].metadata["ref"] == "N2" and result[0].metadata["codes"] == ["8504.40.9580"]
    assert result[0].metadata["rerank_score"] == 0.8
    expected = estimate_tokens(query) * 2 + sum(estimate_tokens(d.page_content) for d in candidates)
    assert {d.metadata["rerank_tokens"] for d in result} == {expected}


def test_rerank_without_chunk_ids_raises() -> None:
    reranked = RerankRetriever(
        base=Fixed(documents=[doc(1)]), reranker=ByScore(scores={1: 0.5}, drop_metadata=True), k=5
    )
    with pytest.raises(RetrievalError, match="chunk_id"):
        reranked.invoke("q")


def test_rerank_of_no_candidates_returns_nothing() -> None:
    reranker = ByScore(scores={})
    assert RerankRetriever(base=Fixed(documents=[]), reranker=reranker, k=5).invoke("q") == []
    assert reranker.calls == 0


def settings(**keys: Any) -> Settings:
    base: dict[str, Any] = {
        "database_url": f"postgresql://u:{LEAK}@localhost/db",
        "anthropic_api_key": SecretStr(f"sk-ant-{LEAK}"),
        "nvidia_api_key": SecretStr(f"nvapi-{LEAK}"),
        "voyage_api_key": SecretStr(f"al-{LEAK}"),
    }
    base.update(keys)
    return Settings(_env_file=None, **base)


def test_nvidia_reranker_asks_for_all_candidates() -> None:
    reranker = build_reranker("nvidia", settings())
    assert isinstance(reranker, NVIDIARerank)
    assert reranker.model == RERANK_MODELS["nvidia"] == "nvidia/nemotron-3.5-rerank-1b"
    assert reranker.top_n == RERANK_CANDIDATES == 30
    assert reranker.truncate == "NONE"
    # The package does not know this model yet: it must call the model's own endpoint.
    assert MODEL_TABLE[RERANK_MODELS["nvidia"]].endpoint == (
        "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-1b/reranking"
    )


def test_building_twice_is_fine() -> None:
    build_reranker("nvidia", settings())
    build_reranker("nvidia", settings())


def test_voyage_reranker_uses_atlas() -> None:
    reranker = build_reranker("voyage", settings())
    assert isinstance(reranker, VoyageAIRerank)
    assert reranker.model == RERANK_MODELS["voyage"] == "rerank-3"
    assert reranker.base_url == VOYAGE_BASE_URL
    assert reranker.truncation is False and reranker.top_k is None


@pytest.mark.parametrize(
    ("kind", "field", "name"),
    [
        ("nvidia", "nvidia_api_key", "NVIDIA_API_KEY"),
        ("voyage", "voyage_api_key", "VOYAGE_API_KEY"),
    ],
)
def test_missing_reranker_key_leaks_nothing(kind: str, field: str, name: str) -> None:
    with pytest.raises(RetrievalError) as caught:
        build_reranker(kind, settings(**{field: None}))  # type: ignore[arg-type]
    assert str(caught.value) == f"{name} is not set: add it to .env"
    assert LEAK not in "".join(traceback.format_exception(caught.value))
