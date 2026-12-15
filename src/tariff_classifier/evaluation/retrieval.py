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
