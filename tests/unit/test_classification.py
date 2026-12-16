import pytest
from pydantic import ValidationError

from tariff_classifier.domain.models import Classification, HTSCode


def test_classification_abstains_with_no_code() -> None:
    c = Classification(code=None)
    assert c.code is None and c.cited_rulings == () and c.cost_usd is None


def test_classification_rejects_negative_cost() -> None:
    with pytest.raises(ValidationError):
        Classification(code=HTSCode.parse("8504.40.9580"), cost_usd=-0.01)


def test_classification_is_frozen() -> None:
    c = Classification(code=None)
    with pytest.raises(ValidationError):
        c.cost_usd = 1.0  # type: ignore[misc]


def test_abstain_reason_defaults_to_none_and_is_kept() -> None:
    assert Classification(code=None).abstain_reason is None
    kept = Classification(code=None, abstain_reason="invalid_code")
    assert kept.abstain_reason == "invalid_code"


def test_abstain_reason_requires_no_code() -> None:
    with pytest.raises(ValidationError):
        Classification(code=HTSCode.parse("8517.62.0090"), abstain_reason="out_of_scope")


def test_unknown_abstain_reason_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Classification(code=None, abstain_reason="tired")


def test_classification_carries_steps_and_step_limit() -> None:
    result = Classification(code=None, abstain_reason="step_limit", steps=("model", "search"))
    assert result.abstain_reason == "step_limit"
    assert result.steps == ("model", "search")


def test_classification_carries_tokens() -> None:
    c = Classification(code=None, input_tokens=10, output_tokens=5)
    assert (c.input_tokens, c.output_tokens) == (10, 5)
    with pytest.raises(ValidationError):
        Classification(code=None, input_tokens=-1)
