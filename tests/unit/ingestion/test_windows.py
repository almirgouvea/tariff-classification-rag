import itertools
from datetime import date

from tariff_classifier.ingestion.chunking import CHANGED_CODE_NOTE, ChunkDraft, estimate_tokens
from tariff_classifier.ingestion.rulings import RulingSections, split_sentences
from tariff_classifier.ingestion.windows import OVERLAP_TOKENS, WINDOW_TOKENS, window_chunks

SUBJECT = "The tariff classification of a desk charger from China"


def sentence(i: int) -> str:
    # About 80 characters, so about 20 tokens each.
    return f"Sentence {i:02d} describes the charger housing, its cable and the plug in detail."


def paragraph(start: int, count: int) -> str:
    return " ".join(sentence(i) for i in range(start, start + count))


def sections(description: tuple[str, ...], analysis: tuple[str, ...] = ()) -> RulingSections:
    return RulingSections(
        subject=SUBJECT,
        description=description,
        analysis=analysis,
        holding=("The applicable subheading will be 8504.40.9580, HTSUS.",),
        recognized=True,
    )


LONG = sections((paragraph(0, 20), paragraph(20, 10)), (paragraph(30, 30),))


def body_sentences(text: str) -> list[str]:
    return split_sentences(text.split("\n\n", 1)[1])


def overlap(prev: list[str], nxt: list[str]) -> list[str]:
    for size in range(min(len(prev), len(nxt)), 0, -1):
        if prev[-size:] == nxt[:size]:
            return nxt[:size]
    return []


def chunks_of(value: RulingSections, *, codes_current: bool = True) -> list[ChunkDraft]:
    return window_chunks("N300001", date(2025, 3, 1), value, codes_current=codes_current)


def test_windows_stay_within_budget() -> None:
    chunks = chunks_of(LONG)
    assert len(chunks) > 1
    assert all(c.tokens <= WINDOW_TOKENS for c in chunks)
    assert all(c.tokens == estimate_tokens(c.text) for c in chunks)
    assert all(c.section == "window" for c in chunks)
    assert [c.position for c in chunks] == list(range(len(chunks)))


def test_consecutive_windows_overlap_by_at_most_80_tokens() -> None:
    bodies = [body_sentences(c.text) for c in chunks_of(LONG)]
    for prev, nxt in itertools.pairwise(bodies):
        shared = overlap(prev, nxt)
        assert shared
        assert estimate_tokens(" ".join(shared)) <= OVERLAP_TOKENS


def test_every_sentence_appears_in_order() -> None:
    bodies = [body_sentences(c.text) for c in chunks_of(LONG)]
    seen = list(bodies[0])
    for prev, nxt in itertools.pairwise(bodies):
        seen.extend(nxt[len(overlap(prev, nxt)) :])
    expected = [
        s
        for unit in (*LONG.description, *LONG.analysis, *LONG.holding)
        for s in split_sentences(unit)
    ]
    assert seen == expected


def test_a_sentence_longer_than_the_window_is_a_window_of_its_own() -> None:
    huge = "This sentence is very long " + "and keeps going " * 150 + "until it ends."
    chunks = chunks_of(sections((sentence(1), huge, sentence(2))))
    assert [huge] in [body_sentences(c.text) for c in chunks]
    assert body_sentences(chunks[-1].text)[-1].startswith("The applicable subheading")


def test_header_has_ruling_date_subject_and_no_section() -> None:
    (first, *_) = chunks_of(LONG)
    assert first.text.startswith(f"Ruling N300001 (2025-03-01). Subject: {SUBJECT}.\n\n")
    assert "Section:" not in first.text


def test_changed_code_note_in_every_window_when_codes_not_current() -> None:
    chunks = chunks_of(LONG, codes_current=False)
    assert all(CHANGED_CODE_NOTE in c.text.split("\n\n", 1)[0] for c in chunks)
    assert all(CHANGED_CODE_NOTE not in c.text for c in chunks_of(LONG))


def test_short_ruling_is_one_window() -> None:
    (only,) = chunks_of(sections(("The merchandise is a desk charger.",)))
    assert body_sentences(only.text) == [
        "The merchandise is a desk charger.",
        "The applicable subheading will be 8504.40.9580, HTSUS.",
    ]
