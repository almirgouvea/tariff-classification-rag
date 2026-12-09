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
