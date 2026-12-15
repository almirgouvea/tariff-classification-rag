"""The codes each ruling assigns, from the committed manifest, for scoring citations."""

from collections.abc import Mapping, Sequence

from pydantic import ValidationError

from tariff_classifier.domain.models import HTSCode


def ruling_codes(rows: Sequence[Mapping[str, str]]) -> dict[str, tuple[HTSCode, ...]]:
    """Ruling number -> the codes in its `tariffs` column; unreadable codes are dropped."""
    codes: dict[str, tuple[HTSCode, ...]] = {}
    for row in rows:
        parsed = []
        for raw in row.get("tariffs", "").split(";"):
            if not raw.strip():
                continue
            try:
                parsed.append(HTSCode.parse(raw))
            except ValidationError:
                continue
        codes[row["ruling_number"]] = tuple(parsed)
    return codes
