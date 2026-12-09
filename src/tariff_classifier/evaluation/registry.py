"""The classifiers the run command knows, by name.

Each factory gets a FactoryContext (never the evaluation directory, so no classifier can read
the labels) and returns a Classifier: the classify function, the configuration recorded in
run.json, and a close hook the run calls at the end, even after Ctrl+C.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from tariff_classifier.domain.models import Classification
from tariff_classifier.evalset.pool import read_manifest
from tariff_classifier.evaluation.baselines import always_abstain, most_common_code
from tariff_classifier.evaluation.runner import Classify


def _nothing() -> None:
    return None


@dataclass(frozen=True)
class FactoryContext:
    data_dir: Path
    index_exclusions: frozenset[str]
    run_id: str
    set_name: Literal["dev", "test"]


@dataclass(frozen=True)
class Classifier:
    classify: Classify
    config: dict[str, str]
    close: Callable[[], None] = _nothing  # flushes pending traces; never raises


Factory = Callable[[FactoryContext], Classifier]


def _always_abstain(context: FactoryContext) -> Classifier:
    return Classifier(always_abstain, {})


def _most_common(context: FactoryContext) -> Classifier:
    manifest = read_manifest(context.data_dir / "manifest" / "rulings.csv")
    code = most_common_code(manifest, context.index_exclusions)

    def classify(description: str) -> Classification:
        return Classification(code=code, cost_usd=0.0)

    return Classifier(classify, {"code": str(code)})


CLASSIFIERS: dict[str, Factory] = {
    "always-abstain": _always_abstain,
    "most-common": _most_common,
}
