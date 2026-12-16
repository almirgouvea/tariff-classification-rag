import pytest

from tariff_classifier.evaluation.scoring import compare, is_correct, process_metrics, score

from .cases import case, pred


def test_levels_and_short_answers() -> None:  # Review Focus 5
    c = case("N1", "8523.52.0010")
    assert is_correct(c, pred("N1", "8523.52.00"), 8)
    assert is_correct(c, pred("N1", "8523.52"), 6)
    assert not is_correct(c, pred("N1", "8523.52"), 8)  # shorter than the level: wrong
    assert not is_correct(c, pred("N1", "8523.59.0000"), 6)
    assert is_correct(c, pred("N1", "8523520010"), 8)


def test_abstention_error_and_missing_are_wrong_in_scope() -> None:
    c = case("N1", "8504.40.9580")
    assert not is_correct(c, pred("N1"), 4)
    assert not is_correct(c, pred("N1", error="TimeoutError"), 4)
    assert not is_correct(c, None, 4)


def test_out_of_scope_rewards_abstention_only() -> None:
    c = case("N9", None)
    assert is_correct(c, pred("N9"), 6)
    assert not is_correct(c, pred("N9", "8471.30.0100"), 6)
    assert not is_correct(c, pred("N9", error="ValueError"), 6)


def test_score_counts_and_rates() -> None:
    cases = [
        case("N1", "8504.40.9580", 0),
        case("N2", "8518.30.2000", 3),
        case("N3", "8544.42.9090", 9),
        case("N9", None),
    ]
    preds = {
        "N1": pred("N1", "8504.40.9580", cost=0.01, latency=1.0),
        "N2": pred("N2", "8518.29.0000", cost=0.01, latency=2.0),
        "N3": pred("N3", cost=0.01, latency=3.0),
        "N9": pred("N9", cost=0.01, latency=4.0),
    }
    m = score(cases, preds)
    assert (m.accuracy["4"].k, m.accuracy["4"].n) == (2, 3)
    assert (m.accuracy["6"].k, m.accuracy["8"].k) == (1, 1)
    assert (m.abstention.k, m.abstention.n) == (1, 3)
    assert (m.accuracy_when_answered["6"].k, m.accuracy_when_answered["6"].n) == (1, 2)
    assert (m.out_of_scope_abstention.k, m.out_of_scope_abstention.n) == (1, 1)
    by_support = {b: (r.k, r.n) for b, r in m.accuracy_6_by_support.items()}
    assert by_support == {"0": (1, 1), "1-4": (0, 1), "5+": (0, 1)}
    assert m.cost_total_usd == pytest.approx(0.04) and m.cost_mean_usd == pytest.approx(0.01)
    assert m.latency_median_s == 2.5 and m.latency_p95_s == 4.0 and m.complete
    assert m.accuracy["4"].rate == pytest.approx(2 / 3)
    assert m.accuracy["4"].low is not None and m.accuracy["4"].low < 2 / 3


def test_partial_run_keeps_the_full_denominator() -> None:  # Review Focus 2
    cases = [case(f"N{i}", "8504.40.9580") for i in range(4)]
    m = score(cases, {"N0": pred("N0", "8504.40.9580")})
    assert (m.accuracy["6"].k, m.accuracy["6"].n) == (1, 4)
    assert not m.complete and m.n_predicted == 1


def test_no_answers_gives_none_not_division_by_zero() -> None:  # Review Focus 4
    m = score([case("N1", "8504.40.9580")], {"N1": pred("N1")})
    r = m.accuracy_when_answered["6"]
    assert (r.k, r.n, r.rate, r.low) == (0, 0, None, None)
    assert m.cost_total_usd is None and m.latency_mean_s == 1.0


def test_errors_are_counted_and_make_the_run_incomplete() -> None:
    m = score([case("N1", "8504.40.9580")], {"N1": pred("N1", error="TimeoutError")})
    assert m.errors == 1 and not m.complete and m.abstention.k == 0


def test_predictions_for_unknown_ids_are_ignored() -> None:
    m = score([case("N1", "8504.40.9580")], {"N1": pred("N1"), "N7": pred("N7")})
    assert m.n_predicted == 1


def test_compare_pairs_cases_per_level() -> None:
    cases = [case(f"N{i}", "8504.40.9580") for i in range(12)] + [case("N99", None)]
    a = {f"N{i}": pred(f"N{i}", "8504.40.9580" if i < 10 else "8501.10.2000") for i in range(12)}
    b = {f"N{i}": pred(f"N{i}", "8504.40.9580" if i >= 10 else None) for i in range(12)}
    row6 = next(r for r in compare(cases, a, b) if r.level == 6)
    assert (row6.both, row6.only_a, row6.only_b, row6.neither) == (0, 10, 2, 0)
    assert row6.p_value == pytest.approx(0.0386, abs=1e-4)
    assert row6.delta == pytest.approx((2 - 10) / 12)
    assert [r.level for r in compare(cases, a, b)] == [4, 6, 8]


def test_abstain_reasons_are_counted_by_scope() -> None:
    cases = [
        case("N1", "8504.40.9580"),
        case("N2", "8518.30.2000"),
        case("N3", "8544.42.9090"),
        case("N4", "8517.62.0090"),
        case("N9", None),
    ]
    preds = {
        "N1": pred("N1", reason="refused"),
        "N2": pred("N2", reason="invalid_code"),
        "N3": pred("N3", reason="invalid_code"),
        "N4": pred("N4", "8517.62.0090"),
        "N9": pred("N9"),
    }
    m = score(cases, preds)
    assert m.abstain_reasons_in_scope == {"invalid_code": 2, "refused": 1}
    assert m.abstain_reasons_out_of_scope == {"unspecified": 1}


def test_out_of_scope_scoring_ignores_the_reason() -> None:
    assert is_correct(case("N9", None), pred("N9", reason="invalid_code"), 6)


CODE = "8516.50.0060"


def test_process_rules_from_steps() -> None:
    cases = [case("N1", CODE), case("N2", CODE), case("N3", CODE)]
    predictions = {
        "N1": pred("N1", CODE, steps=("model", "search", "model", "hts_lookup:851650", "model")),
        "N2": pred("N2", CODE, steps=("model", "hts_lookup:8516", "model")),
        "N3": pred("N3", CODE, steps=("model", "search", "get_ruling_refused:N1", "model")),
    }
    process = process_metrics(cases, predictions)
    assert process is not None
    assert (process.searched.k, process.searched.n) == (2, 3)
    assert (process.verified_code.k, process.verified_code.n) == (2, 3)
    assert (process.rulings_grounded.k, process.rulings_grounded.n) == (2, 3)
    assert process.tool_use == {"search": 2, "hts_lookup": 2, "get_ruling": 1}
    assert process.model_calls_mean == pytest.approx(7 / 3)  # 3 + 2 + 2 model steps
    assert process.tool_calls_mean == pytest.approx(5 / 3)


def test_over_budget_steps_are_not_tool_uses() -> None:
    steps = ("model", "search", "over_budget:search", "hts_lookup:851650", "model")
    process = process_metrics([case("N1", CODE)], {"N1": pred("N1", CODE, steps=steps)})
    assert process is not None
    assert process.tool_use == {"search": 1, "hts_lookup": 1}
    assert process.tool_calls_mean == 2


def test_hts_lookup_prefix_shorter_than_four_digits_does_not_verify() -> None:
    steps = ("model", "search", "hts_lookup:85", "model")
    process = process_metrics([case("N1", CODE)], {"N1": pred("N1", CODE, steps=steps)})
    assert process is not None
    assert process.verified_code.k == 0


def test_process_metrics_absent_without_steps() -> None:
    metrics = score([case("N1", CODE)], {"N1": pred("N1", CODE)})
    assert metrics.process is None


def test_token_means_skip_missing_counts() -> None:
    cases = [case("N1", CODE), case("N2", CODE), case("N3", CODE)]
    predictions = {
        "N1": pred("N1", CODE).model_copy(update={"input_tokens": 100, "output_tokens": 10}),
        "N2": pred("N2", CODE).model_copy(update={"input_tokens": 300, "output_tokens": 30}),
        "N3": pred("N3", CODE),
    }
    metrics = score(cases, predictions)
    assert (metrics.input_tokens_mean, metrics.output_tokens_mean) == (200.0, 20.0)
    plain = score(cases, {k: pred(k, CODE) for k in ("N1", "N2", "N3")})
    assert (plain.input_tokens_mean, plain.output_tokens_mean) == (None, None)
