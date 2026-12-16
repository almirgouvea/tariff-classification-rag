"""Case and prediction helpers for the evaluation tests. Invented ruling numbers only."""

from datetime import date

from tariff_classifier.domain.models import AbstainReason
from tariff_classifier.evalset.publish import EvalCase
from tariff_classifier.evaluation.scoring import Prediction


def case(id: str, code: str | None, support: int | None = 5, set: str = "dev") -> EvalCase:
    """An in-scope case expecting `code`, or an out-of-scope case when `code` is None.
    The description carries the id, so tests can tell which case a classifier received."""
    return EvalCase.model_validate(
        {
            "id": id,
            "set": set,
            "kind": "in_scope" if code else "out_of_scope",
            "description": f"A device {id} with a housing, a circuit board and a cable.",
            "expected_code": code,
            "heading": code[:4] if code else None,
            "index_support": support if code else None,
            "ruling_date": date(2025, 5, 2),
            "source_url": f"https://rulings.cbp.gov/ruling/{id}",
        }
    )


def pred(
    id: str,
    code: str | None = None,
    *,
    error: str | None = None,
    cost: float | None = None,
    latency: float = 1.0,
    reason: AbstainReason | None = None,
    steps: tuple[str, ...] = (),
) -> Prediction:
    return Prediction(
        id=id,
        code=code,
        cost_usd=cost,
        latency_s=latency,
        error=error,
        abstain_reason=reason,
        steps=steps,
    )
