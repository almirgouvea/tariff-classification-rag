"""Candidate rulings for the evaluation sets, chosen from the stage 1 manifest."""

import csv
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from tariff_classifier.evalset.config import ANOMALIES, OUT_OF_SCOPE_CHAPTERS

Kind = Literal["in_scope", "out_of_scope"]

_IN_SCOPE_CHAPTER = "85"
_ADDITIONAL_DUTY_PREFIX = "9903"  # Chapter 99 lines (e.g. Section 301) are not the product code.


class Candidate(BaseModel):
    """A ruling that may become an evaluation case. `stratum` is the heading or the chapter."""

    model_config = ConfigDict(frozen=True)

    ruling_number: str
    ruling_date: date
    kind: Kind
    stratum: str
    code: str


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _product_codes(row: Mapping[str, str]) -> list[str]:
    codes = [c.strip() for c in row["tariffs"].split(";")]
    return [c for c in codes if c and not c.startswith(_ADDITIONAL_DUTY_PREFIX)]


def chapter85_headings(row: Mapping[str, str]) -> set[str]:
    return {c[:4] for c in _product_codes(row) if c.startswith(_IN_SCOPE_CHAPTER)}


def _in_force(row: Mapping[str, str]) -> bool:
    return (
        row["operationally_revoked"] != "true"
        and not row["revoked_by"]
        and not row["modified_by"]
        and row["ruling_number"] not in ANOMALIES
    )


def _candidate(row: Mapping[str, str], kind: Kind, stratum: str, code: str) -> Candidate:
    return Candidate(
        ruling_number=row["ruling_number"],
        ruling_date=date.fromisoformat(row["ruling_date"]),
        kind=kind,
        stratum=stratum,
        code=code,
    )


def in_scope_candidates(rows: Sequence[Mapping[str, str]]) -> list[Candidate]:
    """Kept rulings with one product code, in chapter 85, valid then and in the current HTS.

    Rulings with a second product code from any chapter cover several items, so their
    description would not have a single right answer.
    """
    out = []
    for row in rows:
        codes = _product_codes(row)
        if (
            row["kept"] == "true"
            and len(codes) == 1
            and codes[0].startswith(_IN_SCOPE_CHAPTER)
            and row["codes_in_hts"] == "all"
            and row["codes_in_hts_ruling_year"] == "all"
            and _in_force(row)
        ):
            out.append(_candidate(row, "in_scope", codes[0][:4], codes[0]))
    return sorted(out, key=lambda c: c.ruling_number)


def out_of_scope_candidates(rows: Sequence[Mapping[str, str]]) -> list[Candidate]:
    """Rulings left out only for their chapter, with one product code in chapter 84 or 90."""
    out = []
    for row in rows:
        codes = _product_codes(row)
        if (
            row["exclusion_reason"] == "chapter"
            and len(codes) == 1
            and codes[0][:2] in OUT_OF_SCOPE_CHAPTERS
            and _in_force(row)
        ):
            out.append(_candidate(row, "out_of_scope", codes[0][:2], codes[0]))
    return sorted(out, key=lambda c: c.ruling_number)
