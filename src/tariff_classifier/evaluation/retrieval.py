"""Measure the search alone, before any LLM, and pick the configurations worth an LLM run.

For each in-scope dev case, the question is searched and the rank of the first chunk whose
ruling or HTS line carries the expected code (at 6 digits, and at 4 as context) is kept.
Out-of-scope cases have no expected code and are left out. Embedding 50 questions is free,
so every configuration can be measured; this is more sensitive than LLM accuracy on 55
cases and separates "did the search find it?" from "did the model use it?".

The selection rule was fixed before any number was seen (rule 9 keeps it on dev): rank by
hit@8 at 6 digits (8 = chunks the prompt gets), then MRR@10, then hit@1. The top
configuration is a finalist; the runner-up too when it is within one case on hit@8. Never
more than two.

Stage 7 compares search variants (full-text, hybrid, rerankers) on one collection, with a
stricter rule also fixed before any number: the same ordering, and a single finalist, the
best variant strictly above the vector search (ties go to the simpler variant). One finalist
means one LLM comparison, with no correction for multiple tests, so the smallest gain the
McNemar test can show stays 6 cases to 0. When nothing beats the vector search, it stays.
Variants are also compared case by case: how many cases the first right chunk moved up or
down, with a sign test (the exact McNemar computation on the cases that moved).
"""

from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from typing import Final, Literal

from langchain_core.documents import Document
from pydantic import BaseModel

from tariff_classifier.domain.models import HTSCode, Level
from tariff_classifier.evalset.publish import EvalCase
from tariff_classifier.evaluation.scoring import SUPPORT_BANDS, Rate, rate_of, support_band
from tariff_classifier.evaluation.stats import mcnemar_p
from tariff_classifier.retrieval.rerank import RerankKind
from tariff_classifier.retrieval.search import VARIANTS, SearchKind, SearchSpec
from tariff_classifier.retrieval.vector import Sources

EVAL_K: Final = 10
SELECTION_K: Final = 8
HIT_KS: Final = (1, 5, SELECTION_K, EVAL_K)

Source = Literal["ruling", "hts"]


class CaseRank(BaseModel):
    id: str
    rank_6: int | None
    rank_4: int | None
    source: Source | None
    support: str


class RetrievalMetrics(BaseModel):
    n: int
    hit_6: dict[str, Rate]
    mrr_6: float | None
    hit_5_heading: Rate
    hit_8_by_source: dict[str, int]
    hit_8_by_support: dict[str, Rate]


class RetrievalResult(BaseModel):
    collection: str
    sources: Sources
    k: int
    embedding_model: str
    inputs_sha256: str
    built_at: datetime
    set_sha256: str
    commit: str
    metrics: RetrievalMetrics
    cases: list[CaseRank]
    # Stage 7; stage-6 files have none of these and read as the vector search.
    search: SearchKind = "vector"
    rerank: RerankKind = "none"
    rerank_model: str | None = None
    candidates: int | None = None
    rrf_k: int | None = None
    fusion_depth: int | None = None

    @property
    def variant(self) -> str:
        return SearchSpec(search=self.search, rerank=self.rerank).variant


def first_hit(
    expected: HTSCode, documents: Sequence[Document], level: Level
) -> tuple[int, Source] | None:
    """Rank (from 1) and source of the first document with a code matching at `level`."""
    for position, document in enumerate(documents, start=1):
        for raw in document.metadata.get("codes", []):
            if expected.matches(HTSCode.parse(raw), level):
                source: Source = "hts" if document.metadata.get("source") == "hts" else "ruling"
                return position, source
    return None


def rank_case(case: EvalCase, documents: Sequence[Document]) -> CaseRank:
    if case.expected_code is None:
        raise ValueError(f"case {case.id} is out of scope: it has no expected code")
    expected = HTSCode.parse(case.expected_code)
    hit_6, hit_4 = first_hit(expected, documents, 6), first_hit(expected, documents, 4)
    return CaseRank(
        id=case.id,
        rank_6=hit_6[0] if hit_6 else None,
        rank_4=hit_4[0] if hit_4 else None,
        source=hit_6[1] if hit_6 else None,
        support=support_band(case.index_support),
    )


def _within(rank: int | None, k: int) -> bool:
    return rank is not None and rank <= k


def score_retrieval(ranks: Sequence[CaseRank]) -> RetrievalMetrics:
    n = len(ranks)
    hit_8 = [r for r in ranks if _within(r.rank_6, SELECTION_K)]
    sources = Counter(r.source for r in hit_8 if r.source)
    return RetrievalMetrics(
        n=n,
        hit_6={str(k): rate_of(sum(_within(r.rank_6, k) for r in ranks), n) for k in HIT_KS},
        mrr_6=(
            sum(1 / r.rank_6 for r in ranks if r.rank_6 is not None and r.rank_6 <= EVAL_K) / n
            if n
            else None
        ),
        hit_5_heading=rate_of(sum(_within(r.rank_4, 5) for r in ranks), n),
        hit_8_by_source={"ruling": sources["ruling"], "hts": sources["hts"]},
        hit_8_by_support={
            band: rate_of(
                sum(_within(r.rank_6, SELECTION_K) for r in ranks if r.support == band),
                sum(r.support == band for r in ranks),
            )
            for band in SUPPORT_BANDS
        },
    )


def _key(result: RetrievalResult) -> tuple[int, float, int]:
    m = result.metrics
    return m.hit_6[str(SELECTION_K)].k, m.mrr_6 or 0.0, m.hit_6["1"].k


def rank_results(results: Sequence[RetrievalResult]) -> list[RetrievalResult]:
    return sorted(results, key=_key, reverse=True)


def select_finalists(results: Sequence[RetrievalResult]) -> list[RetrievalResult]:
    ranked = rank_results(results)
    if len(ranked) < 2:
        return ranked
    top, second = ranked[0], ranked[1]
    gap = _key(top)[0] - _key(second)[0]
    return [top, second] if gap <= 1 else [top]


def select_variant(results: Sequence[RetrievalResult]) -> RetrievalResult | None:
    """The single finalist: the best variant strictly above the vector search, or None."""
    baseline = [r for r in results if r.variant == "vector"]
    if len(baseline) != 1:
        raise ValueError(f"need exactly one vector result, got {len(baseline)}")
    floor = _key(baseline[0])
    above = [r for r in results if _key(r) > floor]
    if not above:
        return None
    return min(
        above,
        key=lambda r: (tuple(-x for x in _key(r)), VARIANTS.index(r.variant)),
    )


class RankComparison(BaseModel):
    a: str
    b: str
    improved: list[str]
    worsened: list[str]
    same: int
    sign_p: float
    hit_8: tuple[int, int, float]  # cases only a finds, only b finds, McNemar p
    hit_1: tuple[int, int, float]


def _paired(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    only_a = sum(x and not y for x, y in zip(a, b, strict=True))
    only_b = sum(y and not x for x, y in zip(a, b, strict=True))
    return only_a, only_b, mcnemar_p(only_a, only_b)


def compare_ranks(a: RetrievalResult, b: RetrievalResult) -> RankComparison:
    """Case by case, where the first right chunk moved from a to b (a miss ranks EVAL_K + 1)."""
    if a.set_sha256 != b.set_sha256:
        raise ValueError("the two results were measured on another dev set")
    if [c.id for c in a.cases] != [c.id for c in b.cases]:
        raise ValueError("the two results must cover the same cases in the same order")
    improved, worsened, same = [], [], 0
    for case_a, case_b in zip(a.cases, b.cases, strict=True):
        rank_a = case_a.rank_6 if case_a.rank_6 is not None else EVAL_K + 1
        rank_b = case_b.rank_6 if case_b.rank_6 is not None else EVAL_K + 1
        if rank_b < rank_a:
            improved.append(case_a.id)
        elif rank_b > rank_a:
            worsened.append(case_a.id)
        else:
            same += 1
    ranks_a = [c.rank_6 for c in a.cases]
    ranks_b = [c.rank_6 for c in b.cases]
    return RankComparison(
        a=a.variant,
        b=b.variant,
        improved=improved,
        worsened=worsened,
        same=same,
        sign_p=mcnemar_p(len(improved), len(worsened)),
        hit_8=_paired(
            [_within(r, SELECTION_K) for r in ranks_a], [_within(r, SELECTION_K) for r in ranks_b]
        ),
        hit_1=_paired([_within(r, 1) for r in ranks_a], [_within(r, 1) for r in ranks_b]),
    )
