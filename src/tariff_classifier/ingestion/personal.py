"""Find personal data left in a chunk after the requester's names were replaced.

The replacement only knows the names in the address block, the greeting and "on behalf of";
a letter can still mention someone else ("as Mr. Doe explained"), or keep the CBP
specialist's contact if the closing was not recognized. These detectors do not depend on
that replacement, so they catch what it missed. A chunk with any hit is refused, together
with its whole ruling: losing a precedent is better than republishing a name.

They err on the side of refusing: a brand such as "Dr. Martens" is refused too.
"""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict

PersonalKind = Literal["honorific_name", "email", "phone", "address"]

_CONTEXT = 20

_PATTERNS: tuple[tuple[PersonalKind, re.Pattern[str]], ...] = (
    ("honorific_name", re.compile(r"\b(?:Mr|Ms|Mrs|Dr)\.?\s+[A-Z][a-z]|\bMiss\s+[A-Z][a-z]")),
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    # 3-3-4 digits; an HTS code is 4-2-4, so it never matches.
    ("phone", re.compile(r"(?<!\d)(?:\(\d{3}\)\s?|\d{3}[-.\s])\d{3}[-.\s]\d{4}(?!\d)")),
    (
        "address",
        # A state and a ZIP code; "NY 81234" and "HQ 95602" are ruling citations, not addresses.
        re.compile(r"\b(?!NY\b|HQ\b)[A-Z]{2}\s+\d{5}(?:-\d{4})?\b|\bSuite\b|\bP\.?\s?O\.?\s+Box\b"),
    ),
)


class PersonalHit(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: PersonalKind
    # Only ever written to the gitignored dry-run report, for the author's review.
    snippet: str


def personal_data_hits(text: str) -> list[PersonalHit]:
    """Every match of every detector, in text order."""
    found: list[tuple[int, PersonalHit]] = []
    for kind, pattern in _PATTERNS:
        for match in pattern.finditer(text):
            start = max(0, match.start() - _CONTEXT)
            snippet = " ".join(text[start : match.end() + _CONTEXT].split())
            found.append((match.start(), PersonalHit(kind=kind, snippet=snippet)))
    return [hit for _, hit in sorted(found, key=lambda pair: pair[0])]
