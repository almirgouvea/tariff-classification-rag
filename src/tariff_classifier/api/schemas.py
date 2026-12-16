"""Request and response bodies of the HTTP service."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints

MIN_CHARS = 3
MAX_CHARS = 4000  # dev and test descriptions run from 209 to 2,599 characters

Description = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=MIN_CHARS, max_length=MAX_CHARS),
]


class ClassifyRequest(BaseModel):
    model_config = ConfigDict(strict=True)

    description: Description


class HtsInfo(BaseModel):
    description: str
    general_rate: str | None


class Citation(BaseModel):
    ruling: str
    url: str
    passages: list[str]


class ClassifyResponse(BaseModel):
    request_id: str
    code: str | None
    abstained: bool
    abstain_reason: str | None
    hts: HtsInfo | None
    citations: list[Citation]
    cost_usd: float | None
    latency_ms: int


class HealthResponse(BaseModel):
    status: Literal["ok"]
    collection: str
    built_at: datetime
