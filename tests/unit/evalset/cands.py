"""Candidate helpers for the evalset tests."""

from datetime import date

from tariff_classifier.evalset.pool import Candidate, Kind


def cand(number: str, stratum: str = "8504", kind: Kind = "in_scope") -> Candidate:
    return Candidate(
        ruling_number=number,
        ruling_date=date(2025, 5, 2),
        kind=kind,
        stratum=stratum,
        code=f"{stratum}.00.0000" if kind == "in_scope" else f"{stratum}01.00.0000",
    )


def singletons(numbers: list[str]) -> dict[str, frozenset[str]]:
    return {n: frozenset({n}) for n in numbers}
