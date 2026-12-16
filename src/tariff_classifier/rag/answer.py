"""The answer an LLM must give, and the rule that turns its code into an accepted HTS code.

A code counts only if it exists in the HTS (CLAUDE.md security rules): the model can name
any string, and an invented code must never reach a user as an answer.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.messages import AIMessage
from pydantic import BaseModel, ConfigDict, Field

from tariff_classifier.domain.models import AbstainReason, HTSCode
from tariff_classifier.rag.pricing import Price, cost_usd

_SEPARATORS = str.maketrans("", "", ". -")


class LlmAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str | None = Field(
        description=(
            "The 10-digit US HTS code in chapter 85 that classifies the product, "
            "or null when the product does not belong in chapter 85."
        )
    )
    rationale: str = Field(description="One or two sentences explaining the choice.")


class RagAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str | None = Field(
        description=(
            "The 10-digit US HTS code in chapter 85 that classifies the product, "
            "or null when the product does not belong in chapter 85."
        )
    )
    rationale: str = Field(description="One or two sentences explaining the choice.")
    cited_rulings: list[str] = Field(
        description=(
            "Numbers of the rulings inside <retrieved_context> that support the code, "
            "for example N345316; empty if none does."
        )
    )


def stop_reason(raw: object) -> str | None:
    """Why the provider stopped, in Anthropic's words, from either metadata format.

    Anthropic reports `stop_reason` ("end_turn", "max_tokens", "refusal"). OpenAI-format APIs
    (NVIDIA's included) report `finish_reason` ("stop", "length") and a `refusal` text; a cut
    answer becomes "max_tokens" and a refusal "refusal", so one rule covers every provider.
    """
    if not isinstance(raw, AIMessage):
        return None
    metadata = raw.response_metadata
    if metadata.get("stop_reason") == "refusal" or metadata.get("refusal"):
        return "refusal"
    reason = metadata.get("stop_reason") or metadata.get("finish_reason")
    if reason == "length":
        return "max_tokens"
    return str(reason) if reason is not None else None


def read_answer[A: BaseModel](
    result: Mapping[str, Any], answer_type: type[A], valid_codes: frozenset[str], price: Price
) -> tuple[HTSCode | AbstainReason, A | None, float | None]:
    """The accepted code (or why there is none), the parsed answer and the call's cost.

    `result` is what `with_structured_output(..., include_raw=True)` returns. Once the
    provider has answered the call is billed, so nothing here raises: a refusal, an answer
    cut at max_tokens (LangChain repairs partial JSON, so it may still parse; it was never
    finished, so it does not count) or an unreadable one becomes an abstention.
    """
    raw = result.get("raw")
    usage = raw.usage_metadata if isinstance(raw, AIMessage) else None
    cost = cost_usd(
        price,
        usage["input_tokens"] if usage else None,
        usage["output_tokens"] if usage else None,
    )
    parsed = result.get("parsed")
    stop = stop_reason(raw)
    if stop == "refusal":
        return "refused", None, cost
    if stop == "max_tokens" or not isinstance(parsed, answer_type):
        return "unparsable", None, cost
    code: str | None = getattr(parsed, "code", None)
    return resolve_code(code, valid_codes), parsed, cost


def usage_tokens(result: Mapping[str, Any]) -> tuple[int | None, int | None]:
    """The input and output tokens the provider reported for one call, if it did."""
    raw = result.get("raw")
    usage = raw.usage_metadata if isinstance(raw, AIMessage) else None
    if not usage:
        return None, None
    return usage["input_tokens"], usage["output_tokens"]


def normalize_ruling(number: str) -> str:
    """A ruling number as the index stores it: "ny n345316 " -> "N345316"."""
    return number.strip().upper().removeprefix("NY ").strip()


def valid_citations(raw: Sequence[str], retrieved: Sequence[str]) -> tuple[str, ...]:
    """The cited rulings that were retrieved, normalized, in the model's order, once each."""
    allowed = set(retrieved)
    kept: list[str] = []
    for citation in raw:
        number = normalize_ruling(citation)
        if number in allowed and number not in kept:
            kept.append(number)
    return tuple(kept)


def resolve_code(raw: str | None, valid_codes: frozenset[str]) -> HTSCode | AbstainReason:
    """The accepted code, or why there is none.

    `valid_codes` holds the chapter 85 codes as the HTS lists them: 10-digit codes, plus an
    8-digit line on its own only when it has several statistical suffixes (a line with a
    single suffix appears only as its 10-digit code). A 10-digit code whose statistical suffix
    does not exist keeps its 8-digit line when that line exists: scoring stops at 8 digits,
    and the line itself is real.
    """
    if raw is None or not raw.strip():
        return "out_of_scope"
    digits = raw.strip().translate(_SEPARATORS)
    if not digits.isascii() or not digits.isdigit():
        return "invalid_code"
    if not digits.startswith("85"):
        return "out_of_scope"
    if len(digits) == 10 and digits in valid_codes:
        return HTSCode(digits=digits)
    if len(digits) in (8, 10) and _line_exists(digits[:8], valid_codes):
        return HTSCode(digits=digits[:8])
    return "invalid_code"


def _line_exists(line: str, valid_codes: frozenset[str]) -> bool:
    return line in valid_codes or any(code.startswith(line) for code in valid_codes)
