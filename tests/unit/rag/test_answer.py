import pytest

from tariff_classifier.domain.models import AbstainReason
from tariff_classifier.rag.answer import LlmAnswer, resolve_code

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
