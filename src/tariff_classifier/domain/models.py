"""Domain value objects."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_VALID_LENGTHS = frozenset({4, 6, 8, 10})
_ASCII_DIGITS = re.compile(r"[0-9]+")

Level = Literal[4, 6, 8, 10]

# Why a classifier gave no code: the product is outside chapter 85, the model named a code
# that is not in the HTS, the model refused, or its answer could not be read.
AbstainReason = Literal["out_of_scope", "invalid_code", "refused", "unparsable", "step_limit"]


class HTSCode(BaseModel):
    """A US Harmonized Tariff Schedule code at 4, 6, 8 or 10 digits.

    The first 6 digits are the international Harmonized System (shared with
    Brazil's NCM and 200+ other countries); digits 7-10 are US-specific.
    """

    model_config = ConfigDict(frozen=True)

    digits: str

    @field_validator("digits")
    @classmethod
    def _check_digits(cls, value: str) -> str:
        if not _ASCII_DIGITS.fullmatch(value):
            raise ValueError(f"HTS code must contain only digits 0-9, got {value!r}")
        if len(value) not in _VALID_LENGTHS:
            raise ValueError(f"HTS code must have 4, 6, 8 or 10 digits, got {len(value)}")
        return value

    @classmethod
    def parse(cls, raw: str) -> "HTSCode":
        """Parse a code as people write it: '8507.60.0020', ' 850760 ', '8507.60.00.20'."""
        return cls(digits=raw.strip().replace(".", ""))

    def _prefix(self, level: Level) -> str | None:
        return self.digits[:level] if len(self.digits) >= level else None

    @property
    def heading(self) -> str:
        return self.digits[:4]

    @property
    def subheading(self) -> str | None:
        return self._prefix(6)

    @property
    def tariff_line(self) -> str | None:
        return self._prefix(8)

    @property
    def statistical(self) -> str | None:
        return self._prefix(10)

    def matches(self, other: "HTSCode", digits: Level) -> bool:
        """True if both codes reach `digits` and agree up to that level."""
        mine, theirs = self._prefix(digits), other._prefix(digits)
        return mine is not None and mine == theirs

    def __str__(self) -> str:
        d = self.digits
        parts = [d[:4], d[4:6], d[6:]]
        return ".".join(p for p in parts if p)


class Classification(BaseModel):
    """What a classifier answers for one product description. `code=None` means it abstains;
    `abstain_reason` may say why."""

    model_config = ConfigDict(frozen=True)

    code: HTSCode | None
    cited_rulings: tuple[str, ...] = ()
    cost_usd: float | None = Field(default=None, ge=0)
    abstain_reason: AbstainReason | None = None
    # What a tool-using classifier did, in order (stage 9): "model", "search",
    # "hts_lookup:<digits>", "get_ruling:<N>", "get_ruling_refused:<N>", "over_budget:<tool>".
    steps: tuple[str, ...] = ()
    # Tokens the provider reported for this question, summed over its calls (stage 10).
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _reason_only_without_code(self) -> "Classification":
        if self.code is not None and self.abstain_reason is not None:
            raise ValueError("an answer with a code has no abstain reason")
        return self
