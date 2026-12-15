"""Reciprocal rank fusion and the hybrid retriever, with fake child retrievers."""

from collections.abc import Sequence

import pytest
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from tariff_classifier.retrieval.hybrid import RRF_K, HybridRetriever, rrf_fuse


def doc(chunk_id: int, **metadata: object) -> Document:
    return Document(page_content=f"chunk {chunk_id}", metadata={"chunk_id": chunk_id, **metadata})


def ids(documents: Sequence[Document]) -> list[int]:
    return [d.metadata["chunk_id"] for d in documents]


class Fixed(BaseRetriever):
    documents: list[Document]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return self.documents


def test_rrf_orders_by_summed_reciprocal_ranks() -> None:
    fused = rrf_fuse([[doc(1), doc(2), doc(3)], [doc(3), doc(1)]])
    assert RRF_K == 60
    assert ids(fused) == [1, 3, 2]
    assert fused[0].metadata["rrf_score"] == pytest.approx(1 / 61 + 1 / 62)


def test_rrf_ties_follow_the_first_ranking() -> None:
    assert ids(rrf_fuse([[doc(1), doc(2)], [doc(2), doc(1)]])) == [1, 2]


def test_shared_chunk_keeps_vector_metadata() -> None:
    fused = rrf_fuse([[doc(1, distance=0.1)], [doc(1, text_rank=0.5)]])
    assert fused[0].metadata["distance"] == 0.1
    assert "text_rank" not in fused[0].metadata


def test_hybrid_returns_vector_results_when_fulltext_is_empty() -> None:
    hybrid = HybridRetriever(
        vector=Fixed(documents=[doc(1), doc(2)]), fulltext=Fixed(documents=[]), k=5
    )
    assert ids(hybrid.invoke("the of and")) == [1, 2]


def test_hybrid_cuts_to_k() -> None:
    hybrid = HybridRetriever(
        vector=Fixed(documents=[doc(1), doc(2), doc(3)]), fulltext=Fixed(documents=[doc(4)]), k=2
    )
    assert ids(hybrid.invoke("q")) == [1, 4]
