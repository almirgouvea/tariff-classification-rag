"""Pure extractors: ruling IDs from seed files and ruling text, and tariff codes from rulings.

Ruling IDs come in three shapes: `N123456` (New York), `H123456` (Headquarters) and legacy
bare six-digit numbers (`882645`). Bare numbers are only trusted in a context that says they
are rulings (a /ruling/ link, a "Ruling Number" column, or a citation prefix), because ZIP
codes and phone fragments look the same.
"""

import csv
import io
import json
import re
from dataclasses import dataclass
from typing import Literal

from pydantic import ValidationError

from tariff_classifier.domain.models import HTSCode

_PREFIXED_ID = re.compile(r"\b[NH]\d{6}\b", re.IGNORECASE)
_LINKED_BARE_ID = re.compile(r"/ruling/(\d{6})\b", re.IGNORECASE)
_BARE_ID = re.compile(r"\d{6}")
_CITED_PREFIXED = re.compile(r"\b[NH]\d{6}\b")
_CITED_BARE = re.compile(
    r"\b(?:NY|HQ|New York Ruling|Headquarters Ruling)(?:\s+Letter)?[\s.:,#-]*(\d{6})\b"
)
_RELATION_ID = re.compile(r"\b[NH]?\d{6}\b")

# Strict on purpose: a code needs its dots, so stray numbers in prose are never codes.
_CODE = r"\d{4}\.\d{2}(?:\.\d{2}(?:\.?\d{2})?)?"
_CODE_FULL = re.compile(_CODE)
_CODE_IN_TEXT = re.compile(rf"(?<![\d.]){_CODE}(?!\d)")
_TARIFF_LABEL = re.compile(r"TARIFF NO\.?:", re.IGNORECASE)
# The holding sentence of a NY ruling: "The applicable subheading for <product> will be <code>".
# Rulings that combine classification and origin often have no "TARIFF NO.:" line.
_HOLDING = re.compile(
    rf"applicable (?:sub)?heading\b.{{0,300}}?\bwill be\s+({_CODE})(?!\d)",
    re.IGNORECASE | re.DOTALL,
)
_FIRST_LETTER = re.compile(r"[A-Za-z]")
_FIELD_SEPARATORS = re.compile(r"[,;\s]+")

TariffSource = Literal["field", "text", "field+text", "missing"]


def extract_seed_ids(text: str, *, csv: bool = False) -> set[str]:
    """Ruling IDs in a seed file saved from the CROSS website (CSV export or HTML page)."""
    ids = {match.upper() for match in _PREFIXED_ID.findall(text)}
    ids.update(_LINKED_BARE_ID.findall(text))
    if csv:
        ids.update(_bare_ids_in_ruling_number_column(text))
    return ids


def _bare_ids_in_ruling_number_column(text: str) -> set[str]:
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return set()
    header = [cell.strip().lower() for cell in rows[0]]
    if "ruling number" not in header:
        return set()
    column = header.index("ruling number")
    return {
        row[column].strip()
        for row in rows[1:]
        if len(row) > column and _BARE_ID.fullmatch(row[column].strip())
    }


def extract_cited_ids(text: str, self_id: str) -> set[str]:
    """Rulings cited in a ruling's text, excluding the ruling itself."""
    ids = set(_CITED_PREFIXED.findall(text))
    ids.update(_CITED_BARE.findall(text))
    ids.discard(self_id)
    return ids


def ids_in_relation(value: object) -> set[str]:
    """Ruling IDs in a relation field (revokedBy, modifies...), whatever its JSON shape."""
    if value is None:
        return set()
    return set(_RELATION_ID.findall(json.dumps(value)))


@dataclass(frozen=True)
class TariffParse:
    codes: tuple[HTSCode, ...]
    source: TariffSource
    n_invalid: int


def _parse_code(token: str) -> HTSCode | None:
    if not _CODE_FULL.fullmatch(token):
        return None
    try:
        return HTSCode.parse(token)
    except ValidationError:
        return None


def _codes_from_field(field: str | None) -> tuple[set[HTSCode], int]:
    codes: set[HTSCode] = set()
    n_invalid = 0
    for token in _FIELD_SEPARATORS.split(field or ""):
        if not token:
            continue
        code = _parse_code(token)
        if code is None:
            n_invalid += 1
        else:
            codes.add(code)
    return codes, n_invalid


def _codes_from_text(text: str) -> set[HTSCode]:
    codes: set[HTSCode] = set()
    for label in _TARIFF_LABEL.finditer(text):
        rest = text[label.end() :]
        letter = _FIRST_LETTER.search(rest)
        segment = rest[: letter.start()] if letter else rest
        for token in _CODE_IN_TEXT.findall(segment):
            code = _parse_code(token)
            if code is not None:
                codes.add(code)
    for token in _HOLDING.findall(text):
        code = _parse_code(token)
        if code is not None:
            codes.add(code)
    return codes


def parse_tariffs(field: str | None, text: str) -> TariffParse:
    """Tariff codes from the API `tariffs` field and the text.

    The text is read in two places: the `TARIFF NO.:` line(s) and the holding sentence
    ("The applicable subheading for ... will be <code>").

    The field is often empty for recent rulings while the text has the codes, so both are
    read and merged. Field tokens that are not valid codes are counted, never kept.
    """
    field_codes, n_invalid = _codes_from_field(field)
    text_codes = _codes_from_text(text)
    source: TariffSource
    if field_codes and text_codes:
        source = "field+text"
    elif field_codes:
        source = "field"
    elif text_codes:
        source = "text"
    else:
        source = "missing"
    merged = field_codes | text_codes
    # "8528.52" in the text and "8528.52.0000" in the field are one code, not two.
    kept = {
        code
        for code in merged
        if not any(other.digits.startswith(code.digits) for other in merged if other != code)
    }
    codes = tuple(sorted(kept, key=lambda code: code.digits))
    return TariffParse(codes=codes, source=source, n_invalid=n_invalid)
