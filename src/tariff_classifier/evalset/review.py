"""The review record: one row per selected ruling, with the reviewer's decision.

evals/review.csv is committed. It holds numbers, sets, statuses and short notes, never
ruling text. It is also the selection's memory: rows are never removed, so a dropped
case stays visible together with the case that replaced it.
"""

import csv
import io
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from tariff_classifier.evalset.pool import Kind

Status = Literal["pending", "ok", "edit", "drop"]
SetName = Literal["dev", "test"]

REVIEW_COLUMNS = ("ruling_number", "set", "kind", "stratum", "status", "replaces", "note")
_LOWERCASE = ("set", "kind", "status")


class ReviewError(ValueError):
    pass


class ReviewRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    ruling_number: str
    set: SetName
    kind: Kind
    stratum: str
    status: Status
    replaces: str = ""
    note: str = ""


def _sort_key(row: ReviewRow) -> tuple[str, str, str]:
    return (row.kind, row.stratum, row.ruling_number)


def read_review(path: Path) -> list[ReviewRow]:
    """Rows of the review file, or [] if it does not exist yet.

    Tolerates what a spreadsheet editor adds: a BOM, CRLF, stray spaces, capitals.
    """
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for raw in csv.DictReader(handle):
            values = {k.strip(): (v or "").strip() for k, v in raw.items() if k}
            for key in _LOWERCASE:
                values[key] = values.get(key, "").lower()
            try:
                rows.append(ReviewRow.model_validate(values))
            except ValidationError as error:
                fields = sorted({str(e["loc"][0]) for e in error.errors() if e["loc"]})
                number = values.get("ruling_number") or "(no number)"
                raise ReviewError(
                    f"{path.name}: ruling {number} has an invalid {', '.join(fields)}"
                ) from None
    return rows


def review_bytes(rows: Sequence[ReviewRow]) -> bytes:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=REVIEW_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in sorted(rows, key=_sort_key):
        writer.writerow(row.model_dump())
    return buffer.getvalue().encode("utf-8")
