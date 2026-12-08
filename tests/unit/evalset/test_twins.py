import pytest

from tariff_classifier.evalset.twins import jaccard, shingles, twin_groups

BASE = " ".join(f"w{i}" for i in range(60))


def test_shingles_are_lowercase_word_windows() -> None:
    got = shingles("A b, C d e f g h I", size=8)
    assert got == {tuple("abcdefgh"), tuple("bcdefghi")}


def test_short_texts_have_no_shingles() -> None:
    assert shingles("only five words in here") == frozenset()


def test_jaccard_is_intersection_over_union() -> None:
    a = frozenset({("x",)} | {(str(i),) for i in range(9)})
    b = frozenset({(str(i),) for i in range(9)} | {("y",)})
    assert jaccard(a, b) == pytest.approx(9 / 11)
    assert jaccard(frozenset(), frozenset()) == 0.0


def test_identical_texts_are_twins_and_groups_are_transitive() -> None:
    a, b = BASE, BASE + " extra tail words here"
    c = BASE + " extra tail words here and more"
    groups = twin_groups({"N1": a, "N2": b, "N3": c, "N4": "totally different text " * 10})
    assert groups["N1"] == groups["N3"] == frozenset({"N1", "N2", "N3"})
    assert groups["N4"] == frozenset({"N4"})


def test_pair_exactly_at_threshold_is_twin() -> None:
    words = [f"w{i}" for i in range(20)]
    a, b = " ".join(words), " ".join([*words[:19], "zz"])
    score = jaccard(shingles(a), shingles(b))
    assert twin_groups({"N1": a, "N2": b}, threshold=score)["N1"] == frozenset({"N1", "N2"})
    assert twin_groups({"N1": a, "N2": b}, threshold=score + 0.01)["N1"] == frozenset({"N1"})
