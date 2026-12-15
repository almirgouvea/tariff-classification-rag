from tariff_classifier.ingestion.rulings import split_ruling
from tests.unit.ingestion.letters import (
    CONTACT_AND_301,
    DEFAULT_DESCRIPTION,
    DEFAULT_REASONING,
    GLUED_GREETING,
    GRI_PARAGRAPH,
    MULTI_PRODUCT,
    NO_HOLDING,
    letter,
)


def test_single_product_letter() -> None:
    sections = split_ruling(letter(sep="\r\r"))
    assert sections.subject == "The tariff classification of a desk charger from China"
    assert sections.description == (DEFAULT_DESCRIPTION,)
    assert sections.analysis == ()
    assert sections.holding == (DEFAULT_REASONING,)
    assert sections.recognized


def test_analysis_paragraphs_go_to_analysis() -> None:
    sections = split_ruling(letter(sep="\r\r", analysis=GRI_PARAGRAPH))
    assert sections.analysis == (GRI_PARAGRAPH,)
    assert sections.holding == (DEFAULT_REASONING,)


def test_multi_product_letter_keeps_every_holding() -> None:
    sections = split_ruling(MULTI_PRODUCT)
    assert len(sections.description) == 2
    assert len(sections.analysis) == 2
    assert len(sections.holding) == 2


def test_flat_letter_is_split_by_sentences() -> None:
    sections = split_ruling(letter(sep="  "))
    assert sections.recognized
    assert sections.holding == (DEFAULT_REASONING,)
    assert " ".join(sections.description) == DEFAULT_DESCRIPTION
    assert sections.subject == "The tariff classification of a desk charger from China"


def test_flat_letter_does_not_split_after_abbreviations() -> None:
    note = "It is assembled in the U.S. Its case is plastic, see Fig. B for a drawing."
    sections = split_ruling(letter(sep="  ", analysis=note + " " + GRI_PARAGRAPH))
    assert any(note in unit for unit in sections.description)


def test_glued_greeting_is_found() -> None:
    sections = split_ruling(GLUED_GREETING)
    assert sections.description == (DEFAULT_DESCRIPTION,)
    assert sections.subject == "The tariff classification of a desk charger from China"


def test_boilerplate_and_contact_are_dropped() -> None:
    sections = split_ruling(letter(sep="\r\r", extra_closing=CONTACT_AND_301))
    every = " ".join(sections.description + sections.analysis + sections.holding)
    for gone in ("9903.88.15", "pat.example@cbp.dhs.gov", "Part 177", "In your letter dated"):
        assert gone not in every
    assert sections.holding == (DEFAULT_REASONING,)


def test_address_block_never_reaches_a_section() -> None:
    sections = split_ruling(letter(sep="\r\r"))
    every = " ".join(
        (sections.subject, *sections.description, *sections.analysis, *sections.holding)
    )
    for gone in ("Jane Roe", "Acme", "100 Main Street", "62701", "Pat Example"):
        assert gone not in every


def test_letter_without_holding_falls_back_to_description() -> None:
    sections = split_ruling(NO_HOLDING)
    assert not sections.recognized
    assert sections.analysis == ()
    assert sections.holding == ()
    assert sections.description[0] == DEFAULT_DESCRIPTION


def test_replacement_character_after_re_is_removed() -> None:
    sections = split_ruling(letter(sep="\r\r").replace("RE: The", "RE: �The"))
    assert sections.subject == "The tariff classification of a desk charger from China"


def test_greeting_without_colon_ends_at_the_line_break() -> None:
    sections = split_ruling(letter(sep="\r\r").replace("Dear Ms. Roe:", "Dear Ms. Roe"))
    assert sections.recognized
    assert sections.description == (DEFAULT_DESCRIPTION,)


def test_long_line_starting_with_the_request_keeps_its_description() -> None:
    # Some letters keep the whole body on one line but break lines in the signature.
    flat_body = (
        letter(sep="  ")
        .replace("Sincerely,", "Sincerely,\r\r")
        .replace("Director", "\r\rDirector\r\r")
    )
    sections = split_ruling(flat_body)
    assert sections.recognized
    assert " ".join(sections.description) == DEFAULT_DESCRIPTION


def test_referrals_to_other_agencies_are_dropped() -> None:
    referral = (
        "This merchandise is regulated by the Food and Drug Administration (FDA). Information "
        "on the act can be obtained by calling FDA at 555-010-0199, or at the Web site "
        "www.example.gov/act. If you wish to obtain an admissibility ruling, you may write to "
        "the following CBP office: Example Branch, 1 Example Street NE Washington, DC 20000."
    )
    sections = split_ruling(letter(sep="\r\r", extra_closing=referral))
    every = " ".join(sections.description + sections.analysis + sections.holding)
    for gone in ("555-010-0199", "www.example.gov", "DC 20000"):
        assert gone not in every
