"""Stratified, seeded selection of evaluation cases, with stable replacements.

The first build fixes every case and its set (dev or test). Later builds only fill the
place of each dropped case with the next candidate of the same stratum, in the same
seeded order, and the newcomer inherits the dropped case's set. No other case moves.
"""

import random
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence

from tariff_classifier.evalset.config import SEED
from tariff_classifier.evalset.pool import Candidate
from tariff_classifier.evalset.review import ReviewRow, SetName

_SETS: tuple[SetName, SetName] = ("dev", "test")


class SelectionError(ValueError):
    pass


def largest_remainder(sizes: Mapping[str, int], total: int) -> dict[str, int]:
    """Split `total` in proportion to `sizes`; leftover units go to the largest remainders
    (ties: stratum name ascending)."""
    whole = sum(sizes.values())
    if whole == 0:
        return dict.fromkeys(sizes, 0)
    quotas = {s: total * n // whole for s, n in sizes.items()}
    leftover = total - sum(quotas.values())
    by_remainder = sorted(sizes, key=lambda s: (-(total * sizes[s] % whole), s))
    for stratum in by_remainder[:leftover]:
        quotas[stratum] += 1
    return quotas


def stratum_order(stratum: str, numbers: Iterable[str]) -> list[str]:
    """The stratum's numbers in a fixed pseudo-random order (seeded by SEED and stratum)."""
    ordered = sorted(numbers)
    random.Random(f"{SEED}:{stratum}").shuffle(ordered)
    return ordered


def _by_stratum(candidates: Sequence[Candidate]) -> dict[str, list[str]]:
    strata: dict[str, list[str]] = defaultdict(list)
    for c in candidates:
        strata[c.stratum].append(c.ruling_number)
    return {s: stratum_order(s, numbers) for s, numbers in sorted(strata.items())}


def _group(groups: Mapping[str, frozenset[str]], number: str) -> frozenset[str]:
    return groups.get(number, frozenset({number}))


def _sorted(rows: Iterable[ReviewRow]) -> list[ReviewRow]:
    return sorted(rows, key=lambda r: (r.kind, r.stratum, r.ruling_number))


def _first_selection(
    candidates: Sequence[Candidate], groups: Mapping[str, frozenset[str]], total: int
) -> list[ReviewRow]:
    strata = _by_stratum(candidates)
    sizes = {s: len({_group(groups, n) for n in numbers}) for s, numbers in strata.items()}
    if total > sum(sizes.values()):
        raise SelectionError(f"asked for {total} cases but only {sum(sizes.values())} exist")
    quotas = largest_remainder(sizes, total)
    kinds = {c.ruling_number: c.kind for c in candidates}
    rows: list[ReviewRow] = []
    for stratum, numbers in strata.items():
        used: set[frozenset[str]] = set()
        for number in numbers:
            if len(used) == quotas[stratum]:
                break
            if _group(groups, number) in used:
                continue
            used.add(_group(groups, number))
            rows.append(
                ReviewRow(
                    ruling_number=number,
                    set=_SETS[len(rows) % 2],
                    kind=kinds[number],
                    stratum=stratum,
                    status="pending",
                )
            )
    return _sorted(rows)


def _replacements(
    candidates: Sequence[Candidate],
    groups: Mapping[str, frozenset[str]],
    existing: Sequence[ReviewRow],
) -> list[ReviewRow]:
    strata = _by_stratum(candidates)
    taken = {r.ruling_number for r in existing}
    replaced = {r.replaces for r in existing if r.replaces}
    blocked = {n for r in existing if r.status != "drop" for n in _group(groups, r.ruling_number)}
    added: list[ReviewRow] = []
    for drop in _sorted(r for r in existing if r.status == "drop"):
        if drop.ruling_number in replaced:
            continue
        pick = next(
            (n for n in strata.get(drop.stratum, []) if n not in taken and n not in blocked),
            None,
        )
        if pick is None:
            raise SelectionError(
                f"stratum {drop.stratum} has no candidate left to replace {drop.ruling_number}"
            )
        taken.add(pick)
        blocked |= _group(groups, pick)
        added.append(
            ReviewRow(
                ruling_number=pick,
                set=drop.set,
                kind=drop.kind,
                stratum=drop.stratum,
                status="pending",
                replaces=drop.ruling_number,
            )
        )
    return added


def select(
    candidates: Sequence[Candidate],
    groups: Mapping[str, frozenset[str]],
    total: int,
    existing: Sequence[ReviewRow],
) -> list[ReviewRow]:
    """Review rows for one kind of case: a fresh selection if `existing` is empty, otherwise
    `existing` plus a replacement for every dropped row that has none yet."""
    if not existing:
        return _first_selection(candidates, groups, total)
    return _sorted([*existing, *_replacements(candidates, groups, existing)])


def cap_per_requester(
    candidates: Sequence[Candidate],
    requesters: Mapping[str, frozenset[str]],
    groups: Mapping[str, frozenset[str]],
    cap: int,
) -> list[Candidate]:
    """The candidates left after keeping, for each requester, only `cap` twin groups chosen
    in a seeded order. Applied before quotas, so quotas and replacements respect the cap."""
    by_requester: dict[frozenset[str], list[str]] = defaultdict(list)
    for c in candidates:
        by_requester[_group(requesters, c.ruling_number)].append(c.ruling_number)
    kept: set[str] = set()
    for requester, numbers in by_requester.items():
        chosen: list[frozenset[str]] = []
        for number in stratum_order(f"requester:{min(requester)}", numbers):
            twin_group = _group(groups, number)
            if twin_group not in chosen and len(chosen) < cap:
                chosen.append(twin_group)
            if twin_group in chosen:
                kept.add(number)
    return sorted((c for c in candidates if c.ruling_number in kept), key=lambda c: c.ruling_number)
