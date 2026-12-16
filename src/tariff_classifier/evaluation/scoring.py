"""Score predictions against the evaluation cases.

In-scope accuracy counts every case of the set: an abstention, a classifier error or a
missing prediction is a wrong answer, so a system cannot look better by answering less.
Out-of-scope cases are right only when the system abstains.
"""

import math
import statistics
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence

from pydantic import BaseModel, ConfigDict

from tariff_classifier.domain.models import AbstainReason, HTSCode, Level
from tariff_classifier.evalset.publish import EvalCase
from tariff_classifier.evaluation.stats import mcnemar_p, wilson_interval

LEVELS: tuple[Level, ...] = (4, 6, 8)
RulingCodes = Mapping[str, tuple[HTSCode, ...]]
SUPPORT_BANDS = ("0", "1-4", "5+")


class Prediction(BaseModel):
    """One line of predictions.jsonl. `code` is the dotted HTS code, None for no answer."""

    model_config = ConfigDict(frozen=True)

    id: str
    code: str | None
    cited_rulings: tuple[str, ...] = ()
    cost_usd: float | None = None
    latency_s: float
    error: str | None = None
    abstain_reason: AbstainReason | None = None
    steps: tuple[str, ...] = ()
    input_tokens: int | None = None
    output_tokens: int | None = None

    @property
    def abstained(self) -> bool:
        return self.code is None and self.error is None


class Rate(BaseModel):
    """k of n, with its 95% Wilson interval; rate and interval are None when n is 0."""

    k: int
    n: int
    rate: float | None
    low: float | None
    high: float | None


class CitationMetrics(BaseModel):
    """Do the cited rulings back the answer? Both at 6 digits.

    supported_6: in-scope cases with the right code and at least one cited ruling that
    assigns it, over all in-scope cases. precision_6: citations whose ruling assigns the
    predicted code, over all citations (a citation for a case with no code backs nothing).
    """

    supported_6: Rate
    precision_6: Rate


class Metrics(BaseModel):
    n_cases: int
    n_predicted: int
    errors: int
    complete: bool
    accuracy: dict[str, Rate]
    accuracy_when_answered: dict[str, Rate]
    abstention: Rate
    out_of_scope_abstention: Rate
    abstain_reasons_in_scope: dict[str, int]
    abstain_reasons_out_of_scope: dict[str, int]
    accuracy_6_by_support: dict[str, Rate]
    cost_total_usd: float | None
    cost_mean_usd: float | None
    latency_mean_s: float | None
    latency_median_s: float | None
    latency_p95_s: float | None
    input_tokens_mean: float | None = None  # over the predictions that report tokens
    output_tokens_mean: float | None = None
    citations: CitationMetrics | None = None
    process: "ProcessMetrics | None" = None


class ProcessMetrics(BaseModel):
    """Process adherence of a tool-using classifier, from the steps it recorded (stage 9).

    The three rules are rates over the in-scope cases answered with steps: it searched, it
    checked the final code with hts_lookup (a prefix of 4+ digits of that code), and it opened
    no ruling a search had not returned. Call counts cover every prediction with steps.
    """

    searched: Rate
    verified_code: Rate
    rulings_grounded: Rate
    model_calls_mean: float
    model_calls_p95: float
    tool_calls_mean: float
    tool_calls_p95: float
    tool_use: dict[str, int]


class PairRow(BaseModel):
    """Paired comparison of runs A and B on the in-scope cases at one level."""

    level: int
    both: int
    only_a: int
    only_b: int
    neither: int
    delta: float  # accuracy of B minus accuracy of A, as a fraction
    p_value: float


def is_correct(case: EvalCase, prediction: Prediction | None, level: Level) -> bool:
    if prediction is None or prediction.error is not None:
        return False
    if case.expected_code is None:
        return prediction.abstained
    if prediction.code is None:
        return False
    expected = HTSCode.parse(case.expected_code)
    return expected.matches(HTSCode.parse(prediction.code), level)


def rate_of(k: int, n: int) -> Rate:
    if n == 0:
        return Rate(k=k, n=n, rate=None, low=None, high=None)
    low, high = wilson_interval(k, n)
    return Rate(k=k, n=n, rate=k / n, low=low, high=high)


def support_band(support: int | None) -> str:
    if not support:
        return "0"
    return "1-4" if support < 5 else "5+"


def _reasons(group: Sequence[EvalCase], predictions: Mapping[str, Prediction]) -> dict[str, int]:
    reasons = Counter(
        p.abstain_reason or "unspecified"
        for c in group
        if (p := predictions.get(c.id)) is not None and p.abstained
    )
    return dict(sorted(reasons.items()))


def _p95(values: Sequence[float]) -> float:
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _backs(code: HTSCode, rulings: Sequence[str], codes: RulingCodes) -> bool:
    return any(code.matches(other, 6) for r in rulings for other in codes.get(r, ()))


def score_citations(
    cases: Sequence[EvalCase], predictions: Mapping[str, Prediction], codes: RulingCodes
) -> CitationMetrics:
    in_scope = [c for c in cases if c.kind == "in_scope"]
    supported = 0
    for c in in_scope:
        p = predictions.get(c.id)
        if p is not None and c.expected_code is not None and is_correct(c, p, 6):
            supported += _backs(HTSCode.parse(c.expected_code), p.cited_rulings, codes)
    cited = backed = 0
    for c in cases:
        p = predictions.get(c.id)
        if p is None:
            continue
        for ruling in p.cited_rulings:
            cited += 1
            backed += p.code is not None and _backs(HTSCode.parse(p.code), (ruling,), codes)
    return CitationMetrics(
        supported_6=rate_of(supported, len(in_scope)), precision_6=rate_of(backed, cited)
    )


def _mean_of(values: Iterable[int | None]) -> float | None:
    known = [v for v in values if v is not None]
    return statistics.fmean(known) if known else None


def score(
    cases: Sequence[EvalCase],
    predictions: Mapping[str, Prediction],
    ruling_codes: RulingCodes | None = None,
) -> Metrics:
    in_scope = [c for c in cases if c.kind == "in_scope"]
    out_of_scope = [c for c in cases if c.kind == "out_of_scope"]
    present = [predictions[c.id] for c in cases if c.id in predictions]
    answered = [c for c in in_scope if (p := predictions.get(c.id)) and p.code is not None]
    abstained = [c for c in in_scope if (p := predictions.get(c.id)) and p.abstained]

    def correct(group: Sequence[EvalCase], level: Level) -> int:
        return sum(is_correct(c, predictions.get(c.id), level) for c in group)

    by_support = {
        band: [c for c in in_scope if support_band(c.index_support) == band]
        for band in SUPPORT_BANDS
    }
    costs = [p.cost_usd for p in present]
    known_costs = [c for c in costs if c is not None]
    cost_total = sum(known_costs) if present and len(known_costs) == len(costs) else None
    latencies = [p.latency_s for p in present]
    errors = sum(p.error is not None for p in present)
    return Metrics(
        n_cases=len(cases),
        n_predicted=len(present),
        errors=errors,
        complete=errors == 0 and len(present) == len(cases),
        accuracy={str(lv): rate_of(correct(in_scope, lv), len(in_scope)) for lv in LEVELS},
        accuracy_when_answered={
            str(lv): rate_of(correct(answered, lv), len(answered)) for lv in LEVELS
        },
        abstention=rate_of(len(abstained), len(in_scope)),
        out_of_scope_abstention=rate_of(correct(out_of_scope, 6), len(out_of_scope)),
        abstain_reasons_in_scope=_reasons(in_scope, predictions),
        abstain_reasons_out_of_scope=_reasons(out_of_scope, predictions),
        accuracy_6_by_support={
            band: rate_of(correct(group, 6), len(group)) for band, group in by_support.items()
        },
        cost_total_usd=cost_total,
        cost_mean_usd=cost_total / len(present) if cost_total is not None else None,
        latency_mean_s=statistics.fmean(latencies) if latencies else None,
        latency_median_s=statistics.median(latencies) if latencies else None,
        latency_p95_s=_p95(latencies) if latencies else None,
        input_tokens_mean=_mean_of(p.input_tokens for p in present),
        output_tokens_mean=_mean_of(p.output_tokens for p in present),
        citations=(
            score_citations(cases, predictions, ruling_codes) if ruling_codes is not None else None
        ),
        process=process_metrics(cases, predictions),
    )


_TOOLS = ("search", "hts_lookup", "get_ruling")


def _tool(step: str) -> str | None:
    """The tool a step used: a refused get_ruling still counts; over_budget does not."""
    name = step.split(":", 1)[0]
    if name == "get_ruling_refused":
        return "get_ruling"
    return name if name in _TOOLS else None


def _verified(steps: Sequence[str], code: str) -> bool:
    digits = code.replace(".", "")
    prefixes = [s.split(":", 1)[1] for s in steps if s.startswith("hts_lookup:")]
    return any(len(p) >= 4 and digits.startswith(p) for p in prefixes)


def process_metrics(
    cases: Sequence[EvalCase], predictions: Mapping[str, Prediction]
) -> ProcessMetrics | None:
    """The process rules and call counts, or None when no prediction recorded steps."""
    with_steps = [p for c in cases if (p := predictions.get(c.id)) is not None and p.steps]
    if not with_steps:
        return None
    answered = [
        p
        for c in cases
        if c.kind == "in_scope"
        and (p := predictions.get(c.id)) is not None
        and p.steps
        and p.code is not None
    ]
    model_calls = [float(p.steps.count("model")) for p in with_steps]
    tool_calls = [float(sum(_tool(s) is not None for s in p.steps)) for p in with_steps]
    uses = Counter(t for p in with_steps for s in p.steps if (t := _tool(s)) is not None)
    return ProcessMetrics(
        searched=rate_of(sum("search" in p.steps for p in answered), len(answered)),
        verified_code=rate_of(
            sum(_verified(p.steps, p.code) for p in answered if p.code is not None),
            len(answered),
        ),
        rulings_grounded=rate_of(
            sum(not any(s.startswith("get_ruling_refused:") for s in p.steps) for p in answered),
            len(answered),
        ),
        model_calls_mean=statistics.fmean(model_calls),
        model_calls_p95=_p95(model_calls),
        tool_calls_mean=statistics.fmean(tool_calls),
        tool_calls_p95=_p95(tool_calls),
        tool_use={t: uses[t] for t in _TOOLS if uses[t]},
    )


def compare(
    cases: Sequence[EvalCase], a: Mapping[str, Prediction], b: Mapping[str, Prediction]
) -> list[PairRow]:
    in_scope = [c for c in cases if c.kind == "in_scope"]
    rows = []
    for level in LEVELS:
        pairs = [
            (is_correct(c, a.get(c.id), level), is_correct(c, b.get(c.id), level)) for c in in_scope
        ]
        only_a = sum(x and not y for x, y in pairs)
        only_b = sum(y and not x for x, y in pairs)
        rows.append(
            PairRow(
                level=level,
                both=sum(x and y for x, y in pairs),
                only_a=only_a,
                only_b=only_b,
                neither=sum(not x and not y for x, y in pairs),
                delta=(only_b - only_a) / len(in_scope) if in_scope else 0.0,
                p_value=mcnemar_p(only_a, only_b),
            )
        )
    return rows
