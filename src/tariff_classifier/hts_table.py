"""The tariff schedule as the classifier and the service read it.

- `codes`: every chapter 85 code in any local HTS file (the yearly basic editions and the
  current release). Evaluation rulings date from 2025 on and may use a code a later revision
  changed, so a code is valid if any of those files has it.
- `sha256`: a short hash of those files, recorded with every run so a run cannot resume
  across an HTS change.
- `entry(code)`: for the service, the code's description (the path of descriptions above it,
  found through the `indent` column) and its general duty rate. A line without a rate takes
  the rate of the nearest line above it that has one (10-digit statistical lines carry none).
  Entries come from the current release only: a code it no longer has gets no entry.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from tariff_classifier.domain.models import HTSCode
from tariff_classifier.errors import ConfigurationError
from tariff_classifier.hashing import file_sha256

_ROW_LENGTHS = frozenset({8, 10})
_SEPARATOR = " > "


def _digits(htsno: object) -> str:
    return str(htsno or "").strip().replace(".", "")


def load_hts_codes(path: Path, *, chapter: str = "85") -> frozenset[str]:
    """8- and 10-digit codes of `chapter` in a raw HTS file (export or basic edition)."""
    rows = json.loads(path.read_bytes())
    codes = set()
    for row in rows:
        digits = _digits(row.get("htsno") if isinstance(row, dict) else None)
        if digits.isdigit() and len(digits) in _ROW_LENGTHS and digits.startswith(chapter):
            codes.add(digits)
    return frozenset(codes)


class HtsEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: HTSCode
    description: str
    general_rate: str | None


@dataclass(frozen=True)
class HtsTable:
    codes: frozenset[str]
    sha256: str
    entries: Mapping[str, HtsEntry] = field(default_factory=dict)

    def entry(self, code: HTSCode) -> HtsEntry | None:
        return self.entries.get(code.digits)


def hts_entries(rows: Sequence[Mapping[str, Any]], *, chapter: str = "85") -> dict[str, HtsEntry]:
    entries: dict[str, HtsEntry] = {}
    path: list[tuple[str, str]] = []  # (description, general rate) of each level above
    for row in rows:
        indent = int(str(row.get("indent") or "0"))
        description = " ".join(str(row.get("description") or "").split())
        path = [*path[:indent], (description, str(row.get("general") or "").strip())]
        digits = _digits(row.get("htsno"))
        if not (digits.isdigit() and len(digits) in _ROW_LENGTHS and digits.startswith(chapter)):
            continue
        rate = next((r for _, r in reversed(path) if r), None)
        entries[digits] = HtsEntry(
            code=HTSCode(digits=digits),
            description=_SEPARATOR.join(d for d, _ in path),
            general_rate=rate,
        )
    return entries


def load_hts(data_dir: Path) -> HtsTable:
    hts = data_dir / "raw" / "hts"
    current = sorted(hts.glob("*_ch85.json"))
    files = sorted([*hts.glob("hts_*_basic.json"), *current])
    if not files:
        raise ConfigurationError(f"no HTS files in {hts}: run fetch-hts first")
    codes = frozenset().union(*(load_hts_codes(path) for path in files))
    listing = "".join(f"{path.name}:{file_sha256(path)}\n" for path in files)
    entries = hts_entries(json.loads(current[-1].read_bytes())) if current else {}
    return HtsTable(
        codes=codes,
        sha256=hashlib.sha256(listing.encode("utf-8")).hexdigest()[:12],
        entries=entries,
    )
