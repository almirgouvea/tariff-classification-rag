"""One searchable line per HTS code, with the full path of descriptions above it.

A tariff line alone often says nothing ("Other", "Brushless"); its meaning comes from the
rows above it, including the unnumbered group rows ("DC:", "Of under 18.65 W:"). Each line
therefore carries the descriptions of every ancestor, found through the `indent` column.
Lines come from the current release only: the index should teach the codes in force.
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from tariff_classifier.domain.models import HTSCode

_SEPARATOR = " > "


class HtsLine(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: HTSCode
    text: str
    # The general rate of duty, kept as metadata; it is not part of the searchable text.
    general: str


def _digits(row: Mapping[str, Any]) -> str:
    return str(row.get("htsno") or "").strip().replace(".", "")


def _part(row: Mapping[str, Any]) -> str:
    htsno = str(row.get("htsno") or "").strip()
    description = " ".join(str(row.get("description") or "").split())
    return f"{htsno} {description}" if htsno else description


def _has_ten_digit_child(rows: Sequence[Mapping[str, Any]], index: int, digits: str) -> bool:
    for row in rows[index + 1 :]:
        following = _digits(row)
        if following:
            return len(following) == 10 and following.startswith(digits)
    return False


def hts_lines(rows: Sequence[Mapping[str, Any]], *, chapter: str = "85") -> list[HtsLine]:
    lines: list[HtsLine] = []
    path: list[str] = []
    for index, row in enumerate(rows):
        indent = int(str(row.get("indent") or "0"))
        path = [*path[:indent], _part(row)]
        digits = _digits(row)
        if not digits.isdigit() or not digits.startswith(chapter):
            continue
        is_leaf = len(digits) == 10 or (
            len(digits) == 8 and not _has_ten_digit_child(rows, index, digits)
        )
        if is_leaf:
            code = HTSCode(digits=digits)
            lines.append(
                HtsLine(
                    code=code,
                    text=f"HTS {code}: {_SEPARATOR.join(path)}",
                    general=str(row.get("general") or ""),
                )
            )
    return lines


def load_hts_lines(path: Path) -> list[HtsLine]:
    rows = json.loads(path.read_bytes())
    if not isinstance(rows, list):
        raise ValueError(f"{path.name} is not a list of HTS rows")
    return hts_lines(rows)
