"""Near-twin rulings: letters CBP issued in batches with almost the same text.

A case's twin in the search index would hand the model the answer, so twins are found
by word-window overlap (Jaccard on 8-word shingles) and grouped transitively.
"""

import re
from collections.abc import Mapping
from itertools import combinations

from tariff_classifier.evalset.config import SHINGLE_WORDS, TWIN_THRESHOLD

Shingle = tuple[str, ...]

_WORD = re.compile(r"\w+")


def shingles(text: str, size: int = SHINGLE_WORDS) -> frozenset[Shingle]:
    words = [w.lower() for w in _WORD.findall(text)]
    return frozenset(tuple(words[i : i + size]) for i in range(len(words) - size + 1))


def jaccard(a: frozenset[Shingle], b: frozenset[Shingle]) -> float:
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def twin_groups(
    bodies: Mapping[str, str], threshold: float = TWIN_THRESHOLD
) -> dict[str, frozenset[str]]:
    """Each ruling number mapped to its group: itself plus every ruling linked to it by a
    chain of pairs scoring at least `threshold`."""
    numbers = sorted(bodies)
    windows = {n: shingles(bodies[n]) for n in numbers}
    parent = {n: n for n in numbers}

    def root(n: str) -> str:
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for a, b in combinations(numbers, 2):
        small, large = sorted((len(windows[a]), len(windows[b])))
        # Jaccard can never exceed small/large, so most pairs are skipped without a set op.
        if large and small / large < threshold:
            continue
        if jaccard(windows[a], windows[b]) >= threshold:
            parent[root(b)] = root(a)
    members: dict[str, set[str]] = {}
    for n in numbers:
        members.setdefault(root(n), set()).add(n)
    return {n: frozenset(members[root(n)]) for n in numbers}
