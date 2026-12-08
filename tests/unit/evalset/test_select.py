import pytest

from tariff_classifier.evalset.select import (
    SelectionError,
    cap_per_requester,
    largest_remainder,
    select,
    stratum_order,
)

from .cands import cand, singletons


def test_largest_remainder_sums_to_total_and_breaks_ties_by_name() -> None:
    assert largest_remainder({"a": 1, "b": 1, "c": 1}, 2) == {"a": 1, "b": 1, "c": 0}
    q = largest_remainder({"8543": 61, "8518": 45, "8501": 7}, 10)
    assert sum(q.values()) == 10 and q["8543"] >= q["8518"] >= q["8501"]
    assert largest_remainder({}, 0) == {}


def test_stratum_order_is_seeded_and_independent_of_input_order() -> None:
    numbers = [f"N3{i:05d}" for i in range(20)]
    assert stratum_order("8504", numbers) == stratum_order("8504", list(reversed(numbers)))
    assert stratum_order("8504", numbers) != sorted(numbers)
    assert stratum_order("8504", numbers) != stratum_order("8518", numbers)


def test_first_selection_is_deterministic_balanced_and_one_per_group() -> None:
    cands = [cand(f"N3{i:05d}", stratum="8504" if i % 2 else "8518") for i in range(40)]
    groups = singletons([c.ruling_number for c in cands])
    groups["N300001"] = groups["N300003"] = frozenset({"N300001", "N300003"})
    first = select(cands, groups, 10, [])
    assert first == select(cands, groups, 10, [])
    assert len(first) == 10 and sum(r.set == "dev" for r in first) == 5
    assert all(r.status == "pending" and r.replaces == "" for r in first)
    assert not {"N300001", "N300003"} <= {r.ruling_number for r in first}


def test_odd_quotas_still_split_evenly_across_strata() -> None:
    cands = [cand(f"N30{s}{i:03d}", stratum=s) for s in ("8501", "8504") for i in range(5)]
    rows = select(cands, singletons([c.ruling_number for c in cands]), 6, [])
    assert sum(r.set == "dev" for r in rows) == 3


def test_drop_is_replaced_in_same_stratum_and_set_without_moving_others() -> None:
    cands = [cand(f"N3{i:05d}") for i in range(10)]
    groups = singletons([c.ruling_number for c in cands])
    first = select(cands, groups, 4, [])
    dropped = first[0].model_copy(update={"status": "drop", "note": "reasoning leaked"})
    second = select(cands, groups, 4, [dropped, *first[1:]])
    new = [r for r in second if r.replaces == dropped.ruling_number]
    assert len(new) == 1 and new[0].set == dropped.set and new[0].status == "pending"
    assert new[0].ruling_number not in {r.ruling_number for r in first}
    kept = {(r.ruling_number, r.set, r.status) for r in first[1:]}
    assert kept <= {(r.ruling_number, r.set, r.status) for r in second}
    assert dropped in second
    assert select(cands, groups, 4, second) == second


def test_replacement_skips_twins_of_active_cases() -> None:
    cands = [cand(f"N3{i:05d}") for i in range(6)]
    groups = singletons([c.ruling_number for c in cands])
    first = select(cands, groups, 2, [])
    active = first[1].ruling_number
    chosen = {r.ruling_number for r in first}
    others = [c.ruling_number for c in cands if c.ruling_number not in chosen]
    twins = frozenset({active, *others[:3]})
    for n in twins:
        groups[n] = twins
    dropped = first[0].model_copy(update={"status": "drop"})
    second = select(cands, groups, 2, [dropped, first[1]])
    [new] = [r for r in second if r.replaces]
    assert new.ruling_number == others[3]


def test_exhausted_stratum_raises() -> None:  # Review Focus 5
    cands = [cand("N300001", stratum="8541")]
    first = select(cands, singletons(["N300001"]), 1, [])
    dropped = first[0].model_copy(update={"status": "drop"})
    with pytest.raises(SelectionError, match="8541"):
        select(cands, singletons(["N300001"]), 1, [dropped])


def test_total_above_available_groups_raises() -> None:
    with pytest.raises(SelectionError):
        select([cand("N300001")], singletons(["N300001"]), 2, [])


def test_cap_per_requester_keeps_at_most_cap_twin_groups() -> None:
    own = [cand(f"N3000{i:02d}", stratum="8518" if i % 2 else "8544") for i in range(10)]
    others = [cand("N300100"), cand("N300101")]
    cands = own + others
    twins = singletons([c.ruling_number for c in cands])
    twins["N300000"] = twins["N300002"] = frozenset({"N300000", "N300002"})
    requesters = {c.ruling_number: frozenset(x.ruling_number for x in own) for c in own}
    requesters |= singletons(["N300100", "N300101"])
    kept = cap_per_requester(cands, requesters, twins, cap=3)
    assert kept == cap_per_requester(list(reversed(cands)), requesters, twins, cap=3)
    own_kept = [c for c in kept if c in own]
    assert len({twins[c.ruling_number] for c in own_kept}) == 3
    assert all(twins[c.ruling_number] <= {k.ruling_number for k in kept} for c in own_kept)
    assert {"N300100", "N300101"} <= {c.ruling_number for c in kept}
    assert kept == sorted(kept, key=lambda c: c.ruling_number)


def _pairs(numbers: list[str]) -> dict[str, frozenset[str]]:
    """Requesters of two rulings each, in order."""
    out: dict[str, frozenset[str]] = {}
    for i in range(0, len(numbers), 2):
        pair = frozenset(numbers[i : i + 2])
        out |= dict.fromkeys(pair, pair)
    return out


def test_a_requesters_cases_share_one_set() -> None:
    numbers = [f"N3{i:05d}" for i in range(12)]
    cands = [cand(n, stratum="8504" if i < 6 else "8518") for i, n in enumerate(numbers)]
    requesters = _pairs(numbers)
    rows = select(cands, singletons(numbers), 8, [], requesters)
    sets: dict[frozenset[str], set[str]] = {}
    for r in rows:
        sets.setdefault(requesters[r.ruling_number], set()).add(r.set)
    assert all(len(s) == 1 for s in sets.values())
    assert abs(sum(r.set == "dev" for r in rows) - 4) <= 1


def test_replacement_avoids_requesters_already_in_the_other_set() -> None:
    numbers = [f"N3{i:05d}" for i in range(6)]
    cands = [cand(n) for n in numbers]
    first = select(cands, singletons(numbers), 2, [])
    dropped = first[0].model_copy(update={"status": "drop"})
    other = first[1]
    unused = [n for n in numbers if n not in {r.ruling_number for r in first}]
    # every unused ruling but one shares the requester of the case in the other set
    shared = frozenset({other.ruling_number, *unused[:-1]})
    requesters = singletons(numbers) | dict.fromkeys(shared, shared)
    second = select(cands, singletons(numbers), 2, [dropped, other], requesters)
    [new] = [r for r in second if r.replaces]
    assert new.ruling_number == unused[-1]


def test_twins_in_different_strata_are_never_both_picked() -> None:
    cands = [cand("N300001", "8504"), cand("N300002", "8518"), cand("N300003", "8518")]
    twins = frozenset({"N300001", "N300002"})
    groups = {"N300001": twins, "N300002": twins, "N300003": frozenset({"N300003"})}
    for _ in range(2):  # both stratum orders are seeded; check the outcome, not the order
        rows = select(cands, groups, 2, [])
        numbers = {r.ruling_number for r in rows}
        assert len(rows) == 2 and not twins <= numbers


def test_twins_across_strata_that_leave_a_stratum_short_raise() -> None:
    cands = [cand("N300001", "8504"), cand("N300002", "8518")]
    twins = frozenset({"N300001", "N300002"})
    with pytest.raises(SelectionError):
        select(cands, {"N300001": twins, "N300002": twins}, 2, [])


def test_requester_with_active_cases_in_both_sets_raises() -> None:
    numbers = [f"N3{i:05d}" for i in range(4)]
    cands = [cand(n) for n in numbers]
    rows = select(cands, singletons(numbers), 2, [])
    sets = {r.set for r in rows}
    assert sets == {"dev", "test"}
    same = frozenset(r.ruling_number for r in rows)
    requesters = {n: same if n in same else frozenset({n}) for n in numbers}
    with pytest.raises(SelectionError, match="both sets"):
        select(cands, singletons(numbers), 2, rows, requesters)
