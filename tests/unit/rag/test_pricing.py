import pytest

from tariff_classifier.rag.pricing import PRICES, cost_usd

HAIKU = PRICES["claude-haiku-5-5"]


def test_haiku_price_is_the_one_checked() -> None:
    assert (HAIKU.input_per_mtok, HAIKU.output_per_mtok) == (0.10, 0.50)


def test_cost_from_token_counts() -> None:
    assert cost_usd(HAIKU, 1_000, 2_000) == pytest.approx(0.0011)


def test_unknown_usage_gives_unknown_cost() -> None:
    assert cost_usd(HAIKU, None, 10) is None
    assert cost_usd(HAIKU, 10, None) is None


def test_zero_tokens_cost_zero() -> None:
    assert cost_usd(HAIKU, 0, 0) == 0.0
