from datetime import UTC, datetime
from typing import Any

import pytest
from langchain_core.documents import Document

from tariff_classifier.domain.models import HTSCode
from tariff_classifier.evaluation.retrieval import (
    CaseRank,
    RetrievalMetrics,
    RetrievalResult,
    first_hit,
    rank_case,
    rank_results,
    score_retrieval,
    select_finalists,
)
from tariff_classifier.evaluation.scoring import rate_of

from .cases import case


def doc(*codes: str, source: str = "ruling", ref: str = "N300001") -> Document:
    return Document(
        page_content="text", metadata={"source": source, "ref": ref, "codes": list(codes)}
    )


def rank(r: int | None, support: str = "5+", source: str = "ruling") -> CaseRank:
    return CaseRank(id=f"N{r}", rank_6=r, rank_4=r, source=source if r else None, support=support)


def test_first_hit_is_the_first_document_with_the_code_at_six_digits() -> None:
    docs = [
        doc("8504.10.1000"),
        doc("8517.62.0010", "8504.40.9580", ref="N300002"),
        doc("8504.40.9580"),
    ]
    assert first_hit(HTSCode.parse("8504.40.9580"), docs, 6) == (2, "ruling")
    assert first_hit(HTSCode.parse("8504.40.9580"), docs, 4) == (1, "ruling")


def test_an_eight_digit_hts_line_counts_at_six_digits() -> None:
    docs = [doc("8517.62.00", source="hts", ref="8517.62.00")]
    assert first_hit(HTSCode.parse("8517.62.0090"), docs, 6) == (1, "hts")


def test_no_hit_is_none() -> None:
    assert first_hit(HTSCode.parse("8517.62.0090"), [doc("8504.40.9580")], 6) is None
    assert first_hit(HTSCode.parse("8517.62.0090"), [], 6) is None


def test_rank_case_records_both_levels_source_and_support_band() -> None:
    ranked = rank_case(
        case("N1", "8504.40.9580", 3), [doc("8504.10.0000"), doc("8504.40.9580", source="hts")]
    )
    assert ranked == CaseRank(id="N1", rank_6=2, rank_4=1, source="hts", support="1-4")


def test_metrics_hit_at_k_and_mrr() -> None:
    m = score_retrieval([rank(1), rank(3), rank(9), rank(None)])
    assert m.n == 4
    assert (m.hit_6["1"].k, m.hit_6["5"].k, m.hit_6["8"].k, m.hit_6["10"].k) == (1, 2, 2, 3)
    assert m.mrr_6 == pytest.approx((1 + 1 / 3 + 1 / 9 + 0) / 4)
    assert m.hit_5_heading.k == 2


def test_hits_are_split_by_source_and_support() -> None:
    m = score_retrieval(
        [rank(1, "5+", "hts"), rank(2, "0", "ruling"), rank(9, "0"), rank(None, "1-4")]
    )
    assert m.hit_8_by_source == {"ruling": 1, "hts": 1}
    assert (m.hit_8_by_support["0"].k, m.hit_8_by_support["0"].n) == (1, 2)
    assert m.hit_8_by_support["1-4"].k == 0


def test_no_cases_gives_empty_rates() -> None:
    m = score_retrieval([])
    assert m.n == 0 and m.mrr_6 is None and m.hit_6["8"].rate is None


def res(
    name: str, hit8: int, mrr: float = 0.5, hit1: int = 10, sources: Any = "all"
) -> RetrievalResult:
    hits = {k: rate_of(v, 50) for k, v in {"1": hit1, "5": hit8, "8": hit8, "10": hit8}.items()}
    metrics = RetrievalMetrics(
        n=50,
        hit_6=hits,
        mrr_6=mrr,
        hit_5_heading=rate_of(hit8, 50),
        hit_8_by_source={},
        hit_8_by_support={},
    )
    return RetrievalResult(
        collection=name,
        sources=sources,
        k=10,
        embedding_model="m",
        inputs_sha256="0" * 64,
        built_at=datetime(2026, 12, 15, tzinfo=UTC),
        set_sha256="s",
        commit="c",
        metrics=metrics,
        cases=[],
    )


def names(results: list[RetrievalResult]) -> list[str]:
    return [r.collection for r in results]


def test_ranking_uses_hit8_then_mrr_then_hit1() -> None:
    ranked = rank_results(
        [res("a", 38), res("b", 40, 0.4), res("c", 40, 0.6), res("d", 40, 0.6, hit1=12)]
    )
    assert names(ranked) == ["d", "c", "b", "a"]


def test_runner_up_within_one_case_is_a_finalist() -> None:
    assert names(select_finalists([res("a", 40), res("b", 39, 0.4)])) == ["a", "b"]


def test_runner_up_two_cases_behind_is_not() -> None:
    assert names(select_finalists([res("a", 40), res("b", 38)])) == ["a"]


def test_never_more_than_two_finalists_and_mrr_picks_them() -> None:
    picked = select_finalists([res("a", 40, 0.5), res("b", 39, 0.4), res("c", 39, 0.6)])
    assert names(picked) == ["a", "c"]


def test_same_collection_with_another_filter_is_another_configuration() -> None:
    picked = select_finalists([res("a", 40, sources="all"), res("a", 40, 0.4, sources="rulings")])
    assert [(r.collection, r.sources) for r in picked] == [("a", "all"), ("a", "rulings")]


def test_no_results_no_finalists() -> None:
    assert select_finalists([]) == []
