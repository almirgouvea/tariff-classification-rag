"""Search variants: names, recorded configuration and how each retriever tree is composed."""

from typing import Any

import pytest
from langchain_core.documents import BaseDocumentCompressor
from langchain_core.retrievers import BaseRetriever

from tariff_classifier.retrieval.fulltext import PgFullTextRetriever
from tariff_classifier.retrieval.hybrid import HybridRetriever
from tariff_classifier.retrieval.rerank import RerankRetriever
from tariff_classifier.retrieval.search import (
    VARIANTS,
    SearchSpec,
    compose_retriever,
    search_config,
)
from tariff_classifier.retrieval.vector import PgVectorRetriever
from tests.unit.ingestion.fakes import HashEmbedding
from tests.unit.retrieval.test_rerank import ByScore


def test_variant_names_round_trip() -> None:
    assert VARIANTS == (
        "vector",
        "fts",
        "hybrid",
        "vector+nvidia",
        "vector+voyage",
        "hybrid+nvidia",
        "hybrid+voyage",
    )
    for name in VARIANTS:
        assert SearchSpec.parse(name).variant == name
    assert SearchSpec().is_default and not SearchSpec(search="fts").is_default
    with pytest.raises(ValueError, match="vector\\+cohere"):
        SearchSpec.parse("vector+cohere")


def test_default_search_adds_no_config() -> None:
    assert search_config(SearchSpec()) == {}


def test_hybrid_voyage_config() -> None:
    assert search_config(SearchSpec(search="hybrid", rerank="voyage")) == {
        "search": "hybrid",
        "rerank": "voyage",
        "rerank_model": "rerank-3",
        "rerank_price_per_mtok": "0.05",
        "candidates": "30",
        "rrf_k": "60",
        "fusion_depth": "50",
    }


def test_fts_config_marks_what_does_not_apply() -> None:
    config = search_config(SearchSpec(search="fts"))
    assert config["rerank_model"] == config["candidates"] == config["rrf_k"] == "none"


def shape(retriever: BaseRetriever) -> Any:
    if isinstance(retriever, RerankRetriever):
        return ("rerank", retriever.k, shape(retriever.base))
    if isinstance(retriever, HybridRetriever):
        return ("hybrid", retriever.k, shape(retriever.vector), shape(retriever.fulltext))
    if isinstance(retriever, PgVectorRetriever):
        return ("vector", retriever.k)
    if isinstance(retriever, PgFullTextRetriever):
        return ("fts", retriever.k)
    raise AssertionError(type(retriever))


@pytest.mark.parametrize(
    ("variant", "expected"),
    [
        ("vector", ("vector", 8)),
        ("fts", ("fts", 8)),
        ("hybrid", ("hybrid", 8, ("vector", 50), ("fts", 50))),
        ("vector+nvidia", ("rerank", 8, ("vector", 30))),
        ("hybrid+voyage", ("rerank", 8, ("hybrid", 30, ("vector", 50), ("fts", 50)))),
    ],
)
def test_compose_builds_each_variant(variant: str, expected: Any) -> None:
    made: list[str] = []

    def make_reranker(kind: str) -> BaseDocumentCompressor:
        made.append(kind)
        return ByScore(scores={})

    retriever = compose_retriever(
        SearchSpec.parse(variant),
        connect=lambda: None,  # type: ignore[arg-type,return-value]
        collection="c",
        embedding_model="fake/model",
        embeddings=HashEmbedding(4),
        sources="rulings",
        k=8,
        make_reranker=make_reranker,
    )
    assert shape(retriever) == expected
    assert made == ([variant.split("+")[1]] if "+" in variant else [])
