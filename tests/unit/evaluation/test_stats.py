import pytest

from tariff_classifier.evaluation.stats import mcnemar_p, wilson_interval


def test_wilson_zero_and_all() -> None:
    assert wilson_interval(0, 50) == pytest.approx((0.0, 0.0713), abs=1e-4)
    assert wilson_interval(50, 50) == pytest.approx((0.9287, 1.0), abs=1e-4)
    low, high = wilson_interval(30, 50)
    assert 0.0 <= low < 0.6 < high <= 1.0


def test_wilson_rejects_bad_counts() -> None:
    for k, n in ((0, 0), (3, 2), (-1, 5)):
        with pytest.raises(ValueError):
            wilson_interval(k, n)


def test_mcnemar_reference_values() -> None:
    assert mcnemar_p(10, 2) == pytest.approx(0.0386, abs=1e-4)
    assert mcnemar_p(2, 10) == mcnemar_p(10, 2)
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(3, 3) == 1.0
