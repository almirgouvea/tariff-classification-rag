import pytest

from tariff_classifier.evalset.describe import (
    body_after_dear,
    description_problems,
    extract_description,
    normalize_space,
)

from .texts import DEFAULT_DESCRIPTION, ruling_text

CLEAN = normalize_space(DEFAULT_DESCRIPTION)


def test_normalize_space() -> None:
    assert normalize_space("  a\r\rb\r\n c \n\n d  ") == "a b c d"


def test_extracts_from_start_phrase_to_first_end_marker() -> None:
    assert extract_description(ruling_text()) == CLEAN


@pytest.mark.parametrize(
    "start",
    [
        "The merchandise under consideration is",
        "The item concerned is",
        "The items concerned are",
        "The merchandise at issue is",
        "The product under consideration is",
    ],
)
def test_start_phrases_case_insensitive(start: str) -> None:
    desc = f"{start} a desk lamp " + "with a long cord " * 10 + "."
    got = extract_description(ruling_text(description=desc.upper()))
    assert got is not None and got.startswith(start.upper())


def test_described_as_starts_at_its_sentence() -> None:
    desc = "The product is described as a wireless doorbell kit. " + "It has a chime. " * 6
    got = extract_description(ruling_text(description=desc))
    assert got is not None and got.startswith("The product is described as")


def test_earliest_start_phrase_wins() -> None:
    desc = "The item concerned is a lamp. " + "It is described as a lamp with a cord. " * 4
    got = extract_description(ruling_text(description=desc))
    assert got is not None and got.startswith("The item concerned is")


@pytest.mark.parametrize(
    "marker",
    [
        "The applicable subheading for",
        "In your letter, you suggest",
        "In your request, you propose",
        "The classification of merchandise under the HTSUS is",
        "Under the General Rules of Interpretation (GRI) it",
        "The Explanatory Notes say",
        "It is not covered by heading 8543",
        "The rate of duty will be",
        "This ruling is being issued",
    ],
)
def test_stops_at_the_sentence_with_an_end_marker(marker: str) -> None:
    got = extract_description(ruling_text(reasoning=f"{marker} something else entirely."))
    assert got == CLEAN


def test_no_start_phrase_returns_none() -> None:
    assert extract_description(ruling_text(description="A lamp. " * 20)) is None


def test_start_phrase_only_counts_after_dear() -> None:
    text = "The item concerned is in the header.  " + ruling_text(description="A lamp. " * 20)
    assert extract_description(text) is None


@pytest.mark.parametrize("sep", ["  ", "\r", "\r\n", "\n", "\r\r"])
def test_line_break_styles(sep: str) -> None:  # Review Focus 1
    assert extract_description(ruling_text(sep=sep)) == CLEAN


@pytest.mark.parametrize(
    "bad",
    [
        "It falls in 8504.40 as a charger.",
        "Its heading is clear.",
        "Its subheading is clear.",
        "See the HTSUS notes.",
        "See the HTS notes.",
        "Under GRI 1 it is a lamp.",
        "Explanatory Note 85.04 applies.",
        "This classification fits.",
        "It is classified as a lamp.",
    ],
)
def test_problems_flag_classification_hints(bad: str) -> None:
    assert description_problems(f"{CLEAN} {bad}")


def test_problems_flag_length() -> None:
    assert description_problems("word " * 29)
    assert description_problems("word " * 401)
    assert description_problems("word " * 30) == []
    assert description_problems(CLEAN) == []


def test_body_after_dear() -> None:
    body = body_after_dear(ruling_text(sep="\r"))
    assert body.startswith("Dear Ms. Roe:") and "Main Street" not in body
    assert body_after_dear("no greeting\r\rhere") == "no greeting here"


@pytest.mark.parametrize(
    "marker",
    [
        "It is the opinion of this office that the remote imparts it.",
        "The remote controls impart the essential character of the set.",
    ],
)
def test_stops_at_cbp_opinion(marker: str) -> None:
    assert extract_description(ruling_text(reasoning=marker)) == CLEAN


def test_ruling_reference_is_a_problem() -> None:
    assert description_problems(f"{CLEAN} It was the subject of NY N306009.")
    assert description_problems(f"{CLEAN} See HQ H301234.")


def test_trailing_sentence_announcing_a_list_is_dropped() -> None:
    desc = DEFAULT_DESCRIPTION + " Your procedure for producing it is the following:"
    assert extract_description(ruling_text(description=desc)) == CLEAN


@pytest.mark.parametrize(
    "marker",
    [
        "As provided by Note 4 to Section XVI, these units are one.",
        "Based upon the information provided, it is our view that they are parts.",
        "Both are integral, constituent, or component parts of the scope.",
        "The three units would be considered a functional unit.",
    ],
)
def test_stops_at_legal_notes_and_views(marker: str) -> None:
    assert extract_description(ruling_text(reasoning=marker)) == CLEAN


def test_body_after_dear_in_a_glued_letter() -> None:
    body = body_after_dear(ruling_text(sep=""))
    assert body.startswith("Dear Ms. Roe:") and "Main Street" not in body
