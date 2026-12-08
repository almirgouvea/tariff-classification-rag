"""The published evaluation cases and the list of rulings the search index must refuse.

Nothing is written unless every case passes the description checks and the requester
gate. Error messages name rulings and problems, never text or names.
"""

import csv
import io
import json
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from tariff_classifier.evalset.describe import description_problems, normalize_space
from tariff_classifier.evalset.pool import Candidate, Kind, chapter85_headings
from tariff_classifier.evalset.redact import leftover_terms
from tariff_classifier.evalset.review import ReviewRow, SetName

SOURCE_URL = "https://rulings.cbp.gov/ruling/{number}"


class PublishError(ValueError):
    pass


class EvalCase(BaseModel):
    """One evaluation case. Out-of-scope cases expect the system to abstain."""

    model_config = ConfigDict(frozen=True)

    id: str
    set: SetName
    kind: Kind
    description: str
    expected_code: str | None
    heading: str | None
    index_support: int | None
    ruling_date: date
    source_url: str


def read_edit(path: Path) -> str:
    """A reviewer's edited description, normalized whatever editor saved it."""
    return normalize_space(path.read_text(encoding="utf-8-sig"))


def build_cases(
    rows: Sequence[ReviewRow],
    candidates: Mapping[str, Candidate],
    descriptions: Mapping[str, str],
    terms: Mapping[str, frozenset[str]],
) -> list[EvalCase]:
    """Cases for every row not dropped. Raises PublishError listing every ruling that is
    still pending, fails a description check, or still contains a requester name."""
    problems: list[str] = []
    cases: list[EvalCase] = []
    for row in rows:
        if row.status == "drop":
            continue
        number = row.ruling_number
        if row.status == "pending":
            problems.append(f"{number}: still pending review")
            continue
        description = descriptions[number]
        issues = description_problems(description)
        if leftover_terms(description, terms[number]):
            issues.append("still contains a requester name")
        if issues:
            problems.append(f"{number}: {'; '.join(issues)}")
            continue
        candidate = candidates[number]
        in_scope = row.kind == "in_scope"
        cases.append(
            EvalCase(
                id=number,
                set=row.set,
                kind=row.kind,
                description=description,
                expected_code=candidate.code if in_scope else None,
                heading=candidate.code[:4] if in_scope else None,
                index_support=None,
                ruling_date=candidate.ruling_date,
                source_url=SOURCE_URL.format(number=number),
            )
        )
    if problems:
        raise PublishError("cannot publish:\n  " + "\n  ".join(problems))
    return sorted(cases, key=lambda c: c.id)


def _numbers(field: str) -> list[str]:
    return [n.strip() for n in field.split(";") if n.strip()]


def index_exclusions(
    cases: Sequence[EvalCase],
    groups: Mapping[str, frozenset[str]],
    manifest: Sequence[Mapping[str, str]],
) -> list[tuple[str, str]]:
    """(ruling_number, reason) for every ruling the index must refuse: the cases, the
    near-twins of in-scope cases, and rulings that revoke or modify a case. Rulings that
    cite a case, or that a case cites, stay: a precedent is legitimate evidence."""
    ids = {c.id for c in cases}
    pairs = {(c.id, f"{c.set}_case") for c in cases}
    for c in cases:
        if c.kind == "in_scope":
            pairs |= {(twin, f"twin_of:{c.id}") for twin in groups.get(c.id, ()) if twin != c.id}
    for row in manifest:
        for relation in ("revokes", "modifies"):
            for target in _numbers(row[relation]):
                if target in ids:
                    pairs.add((row["ruling_number"], f"{relation}:{target}"))
    return sorted(pairs)


def with_index_support(
    cases: Sequence[EvalCase], manifest: Sequence[Mapping[str, str]], excluded: set[str]
) -> list[EvalCase]:
    """Each in-scope case with the number of kept rulings of its heading left in the index."""
    out = []
    for c in cases:
        if c.heading is None:
            out.append(c)
            continue
        support = sum(
            1
            for row in manifest
            if row["kept"] == "true"
            and row["ruling_number"] not in excluded
            and c.heading in chapter85_headings(row)
        )
        out.append(c.model_copy(update={"index_support": support}))
    return out


def jsonl_bytes(cases: Sequence[EvalCase]) -> bytes:
    lines = (
        json.dumps(c.model_dump(mode="json"), ensure_ascii=False)
        for c in sorted(cases, key=lambda c: c.id)
    )
    return "".join(f"{line}\n" for line in lines).encode("utf-8")


def exclusions_bytes(pairs: Sequence[tuple[str, str]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("ruling_number", "reason"))
    writer.writerows(pairs)
    return buffer.getvalue().encode("utf-8")
