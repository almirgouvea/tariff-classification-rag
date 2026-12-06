import pytest
from pydantic import ValidationError

from customs_classifier.domain.models import HTSCode


def test_parse_accepts_dotted_and_plain() -> None:
    assert HTSCode.parse("8507.60.0020").digits == "8507600020"
    assert HTSCode.parse("850760").digits == "850760"
    assert HTSCode.parse("  8507.60 ").digits == "850760"
    assert HTSCode.parse("8507.60.00.20").digits == "8507600020"


@pytest.mark.parametrize(
    "raw",
    [
        "850",
        "85076",
        "8507600",
        "850760002",
        "85076000201",
        "85 07",
        "8507.6A",
        "",
        "\uff18\uff15\uff10\uff17",  # full-width "8507": str.isdigit() accepts it, HTS does not
    ],
)
def test_parse_rejects_invalid(raw: str) -> None:
    with pytest.raises(ValueError):
        HTSCode.parse(raw)


def test_constructor_validates_digits_too() -> None:
    with pytest.raises(ValidationError):
        HTSCode(digits="8507.60")


def test_levels() -> None:
    code = HTSCode.parse("8507.60.0020")
    assert code.heading == "8507"
    assert code.subheading == "850760"
    assert code.tariff_line == "85076000"
    assert code.statistical == "8507600020"


def test_levels_missing_are_none() -> None:
    code = HTSCode.parse("8507")
    assert code.subheading is None
    assert code.tariff_line is None
    assert code.statistical is None


def test_matches() -> None:
    predicted = HTSCode.parse("8507.60.0020")
    expected = HTSCode.parse("8507.60.0010")
    assert predicted.matches(expected, 6) is True
    assert predicted.matches(expected, 10) is False
    assert HTSCode.parse("8507").matches(HTSCode.parse("8507.60"), 6) is False


def test_str_is_dotted() -> None:
    assert str(HTSCode.parse("8507600020")) == "8507.60.0020"
    assert str(HTSCode.parse("85076000")) == "8507.60.00"
    assert str(HTSCode.parse("850760")) == "8507.60"
    assert str(HTSCode.parse("8507")) == "8507"


def test_is_immutable() -> None:
    code = HTSCode.parse("8507")
    with pytest.raises(ValidationError):
        code.digits = "8508"  # type: ignore[misc]
