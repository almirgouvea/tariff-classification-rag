"""Trivial classifiers that show the floor any real classifier must beat."""

import csv
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

from tariff_classifier.domain.models import Classification, HTSCode


def always_abstain(description: str) -> Classification:
    return Classification(code=None, cost_usd=0.0)


def most_common_code(manifest: Sequence[Mapping[str, str]], excluded: Collection[str]) -> HTSCode:
    """The most frequent chapter 85 code among the rulings left in the index (kept, not
    excluded), never from the evaluation labels. Ties go to the smallest code."""
    counts = Counter(
        code.strip()
        for row in manifest
        if row["kept"] == "true" and row["ruling_number"] not in excluded
        for code in row["tariffs"].split(";")
        if code.strip().startswith("85")
    )
    if not counts:
        raise ValueError("no chapter 85 code among the index rulings")
    code = min(counts, key=lambda c: (-counts[c], c))
    return HTSCode.parse(code)


def read_exclusions(path: Path) -> set[str]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {row["ruling_number"] for row in csv.DictReader(handle)}
