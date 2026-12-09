"""The classifiers the run command knows, by name. Each factory gets (data_dir, evals_dir)
and returns the classifier with the configuration recorded in run.json."""

from collections.abc import Callable
from pathlib import Path

from tariff_classifier.domain.models import Classification
from tariff_classifier.evalset.pool import read_manifest
from tariff_classifier.evaluation.baselines import always_abstain, most_common_code, read_exclusions
from tariff_classifier.evaluation.runner import Classify

Factory = Callable[[Path, Path], tuple[Classify, dict[str, str]]]


def _always_abstain(data_dir: Path, evals_dir: Path) -> tuple[Classify, dict[str, str]]:
    return always_abstain, {}


def _most_common(data_dir: Path, evals_dir: Path) -> tuple[Classify, dict[str, str]]:
    manifest = read_manifest(data_dir / "manifest" / "rulings.csv")
    code = most_common_code(manifest, read_exclusions(evals_dir / "index_exclusions.csv"))

    def classify(description: str) -> Classification:
        return Classification(code=code, cost_usd=0.0)

    return classify, {"code": str(code)}


CLASSIFIERS: dict[str, Factory] = {
    "always-abstain": _always_abstain,
    "most-common": _most_common,
}
