import pytest
from langchain_core.messages import AIMessage

from tariff_classifier.domain.models import AbstainReason
from tariff_classifier.rag.answer import (
    LlmAnswer,
    RagAnswer,
    read_answer,
    resolve_code,
    stop_reason,
    usage_tokens,
    valid_citations,
)
from tariff_classifier.rag.pricing import PRICES

VALID = frozenset({"85176200", "8517620090", "85044095"})


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("8517.62.0090", "8517.62.0090"),
        ("8517620090", "8517.62.0090"),
        ("8517 62 00 90", "8517.62.0090"),
        ("8517-62-0090", "8517.62.0090"),
        (" 8517.62.0090 ", "8517.62.0090"),
        ("8517.62.00", "8517.62.00"),  # a valid 8-digit line
        ("8517.62.0099", "8517.62.00"),  # invented suffix on a real 8-digit line: keep 8
    ],
)
def test_valid_codes_resolve(raw: str, expected: str) -> None:
    assert str(resolve_code(raw, VALID)) == expected


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        (None, "out_of_scope"),
        ("", "out_of_scope"),
        ("  ", "out_of_scope"),
        ("8471.30.0100", "out_of_scope"),  # chapter 84
        ("9018.90.8000", "out_of_scope"),
        ("8599.99.9999", "invalid_code"),  # chapter 85, not in the HTS, prefix not either
        ("8517.62", "invalid_code"),  # 6 digits
        ("8517", "invalid_code"),
        ("85176200901", "invalid_code"),  # 11 digits
        ("not sure", "invalid_code"),
    ],
)
def test_other_answers_abstain(raw: str | None, reason: AbstainReason) -> None:
    assert resolve_code(raw, VALID) == reason


def test_answer_schema_allows_a_null_code() -> None:
    answer = LlmAnswer.model_validate({"code": None, "rationale": "A pump, chapter 84."})
    assert answer.code is None
    schema = LlmAnswer.model_json_schema()
    assert set(schema["required"]) == {"code", "rationale"}


# The HTS lists an 8-digit line on its own only when it has several statistical suffixes;
# a line with a single suffix appears only as its 10-digit code (8528.52.00 -> 8528520000).
ONLY_TEN_DIGITS = frozenset({"8528520000"})


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("8528.52.0080", "8528.52.00"),  # invented suffix on a line listed only by its suffix
        ("8528.52.00", "8528.52.00"),
        ("8528.52.0000", "8528.52.0000"),
    ],
)
def test_a_line_listed_only_by_its_ten_digit_code_still_exists(raw: str, expected: str) -> None:
    assert str(resolve_code(raw, ONLY_TEN_DIGITS)) == expected


def test_a_shared_six_digit_prefix_does_not_make_a_line_exist() -> None:
    assert resolve_code("8528.52.1000", ONLY_TEN_DIGITS) == "invalid_code"


def test_valid_citations_keep_only_retrieved_rulings_in_order() -> None:
    raw = ["n300002", "NY N300001", " N999999 ", "N300002", "8517.62.0090"]
    assert valid_citations(raw, ["N300001", "N300002"]) == ("N300002", "N300001")
    assert valid_citations([], ["N300001"]) == ()


def _result(parsed: object, stop: str = "end_turn") -> dict[str, object]:
    raw = AIMessage(
        content="",
        usage_metadata={"input_tokens": 800, "output_tokens": 1200, "total_tokens": 2000},
        response_metadata={"stop_reason": stop},
    )
    return {"raw": raw, "parsed": parsed, "parsing_error": None}


def test_read_answer_matches_the_llm_only_rules() -> None:
    price = PRICES["claude-haiku-5-5"]
    valid = frozenset({"8517620090"})
    ok = LlmAnswer(code="8517.62.0090", rationale="r")
    outcome, parsed, cost = read_answer(_result(ok), LlmAnswer, valid, price)
    assert str(outcome) == "8517.62.0090" and parsed == ok
    assert cost == pytest.approx(0.00068)
    assert read_answer(_result(ok, "refusal"), LlmAnswer, valid, price)[0] == "refused"
    assert read_answer(_result(ok, "max_tokens"), LlmAnswer, valid, price)[0] == "unparsable"
    assert read_answer(_result(None), LlmAnswer, valid, price)[0] == "unparsable"
    invented = LlmAnswer(code="8517.99.9999", rationale="r")
    assert read_answer(_result(invented), LlmAnswer, valid, price)[0] == "invalid_code"
    rag = RagAnswer(code="8517.62.0090", rationale="r", cited_rulings=["N1"])
    assert read_answer(_result(rag), LlmAnswer, valid, price)[0] == "unparsable"  # wrong type


def test_usage_tokens_reads_usage_metadata() -> None:
    assert usage_tokens(_result(None)) == (800, 1200)
    assert usage_tokens({"raw": None, "parsed": None}) == (None, None)
    assert usage_tokens({"raw": AIMessage(content="")}) == (None, None)


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({"stop_reason": "end_turn"}, "end_turn"),
        ({"stop_reason": "refusal"}, "refusal"),
        ({"stop_reason": "max_tokens"}, "max_tokens"),
        ({"finish_reason": "stop"}, "stop"),
        ({"finish_reason": "length"}, "max_tokens"),
        ({"finish_reason": "stop", "refusal": "I can't help with that"}, "refusal"),
        ({"finish_reason": "stop", "refusal": None}, "stop"),
        ({}, None),
    ],
)
def test_stop_reason_reads_both_formats(metadata: dict[str, object], expected: str | None) -> None:
    assert stop_reason(AIMessage(content="", response_metadata=metadata)) == expected
    assert stop_reason(None) is None


def _openai_result(parsed: object, **metadata: object) -> dict[str, object]:
    raw = AIMessage(
        content="",
        usage_metadata={"input_tokens": 800, "output_tokens": 1200, "total_tokens": 2000},
        response_metadata=metadata,
    )
    return {"raw": raw, "parsed": parsed, "parsing_error": None}


def test_read_answer_openai_format_length_is_unparsable() -> None:
    ok = LlmAnswer(code="8517.62.0090", rationale="r")
    price = PRICES["claude-haiku-5-5"]
    result = _openai_result(ok, finish_reason="length")
    outcome, parsed, cost = read_answer(result, LlmAnswer, frozenset({"8517620090"}), price)
    assert outcome == "unparsable" and parsed is None and cost == pytest.approx(0.00068)


def test_read_answer_openai_format_refusal_is_refused() -> None:
    price = PRICES["claude-haiku-5-5"]
    result = _openai_result(None, finish_reason="stop", refusal="no")
    outcome, _, cost = read_answer(result, LlmAnswer, frozenset(), price)
    assert outcome == "refused" and cost == pytest.approx(0.00068)
