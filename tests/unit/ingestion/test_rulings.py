from tariff_classifier.ingestion.rulings import split_ruling, split_sentences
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


GLUED_OPENER = "\r\r".join(
    [
        "RE: The tariff classification of a desk lamp from China",
        "Dear Ms. Roe:",
        "In your letter dated",
        "May 1, 2026",
        ", you requested a tariff classification ruling on behalf of your client, Example "
        "Lighting Industries Inc.The merchandise under consideration is a desk lamp with a "
        "USB charging port.It is made of aluminum.",
        "The applicable subheading for the desk lamp will be 9405.11.4010, HTSUS.",
        "Sincerely,",
    ]
)


def test_glued_sentences_are_split() -> None:
    assert split_sentences("A ruling for Example Tools Inc.The lamp is white.") == [
        "A ruling for Example Tools Inc.",
        "The lamp is white.",
    ]


def test_glued_split_keeps_us_and_decimals() -> None:
    text = "Sold on the U.S.Market, rated 1.5 watts.The cord is 2.0 m long."
    assert split_sentences(text) == [
        "Sold on the U.S.Market, rated 1.5 watts.",
        "The cord is 2.0 m long.",
    ]


def test_glued_request_opener_is_dropped_and_description_kept() -> None:
    sections = split_ruling(GLUED_OPENER)
    everything = " ".join(sections.description + sections.analysis + sections.holding)
    assert "Example Lighting" not in everything
    assert "you requested" not in everything
    assert sections.description == (
        "The merchandise under consideration is a desk lamp with a USB charging port. "
        "It is made of aluminum.",
    )
    assert sections.analysis == ()


DUTY_NOTICES = "\r\r".join(
    [
        "The duty rate will be 2.7 percent ad valorem.",
        "The duties cited above are current as of this ruling's issuance.",
        "At this time, products of China, Hong",
        "Kong, and Macau will be subject to an additional ad valorem rate of duty of 10 percent.",
        "At this time products from all countries will be subject to an additional 10 percent "
        "ad valorem rate of duty. Your product falls within an excepted subheading.",
        "At the time of entry, you must report the subheading listed above.",
        "On July 30, 2025, Presidential proclamation 10962 imposed additional tariffs on "
        "certain copper products.",
        "Effective April 5, 2025, Executive Orders implemented \u201cReciprocal Tariffs.\u201d "
        "The Solar 201 safeguard establishes a tariff-rate quota and additional duties on "
        "imports of photovoltaic cells.",
        "At",
        "the time of entry,",
        "of duty.",
        "The tariffs and additional duties cited above are current as of this ruling's issuance.",
    ]
)


def test_duty_notices_are_dropped() -> None:
    sections = split_ruling(letter(sep="\r\r", extra_closing=DUTY_NOTICES))
    assert sections.description == (DEFAULT_DESCRIPTION,)
    assert sections.analysis == ()
    assert sections.holding == (DEFAULT_REASONING,)


def test_short_verdicts_are_kept() -> None:
    suggestion = (
        "In your request, you suggest that the correct classification for the charger is "
        "8504.40.9580, HTSUS. We disagree."
    )
    sections = split_ruling(letter(sep="\r\r", analysis=suggestion + "\r\rWe agree."))
    assert sections.analysis == (suggestion, "We agree.")


def test_sentence_broken_across_lines_is_rejoined() -> None:
    description = (
        "The cold plate is attached to the battery modules inside the XRANGE\r\r"
        "lithium-ion battery pack, and it is only used with this battery assembly."
    )
    sections = split_ruling(letter(sep="\r\r", description=description))
    assert sections.description == (
        "The cold plate is attached to the battery modules inside the XRANGE lithium-ion "
        "battery pack, and it is only used with this battery assembly.",
    )


def test_line_ending_a_sentence_is_not_joined_to_the_next() -> None:
    description = "The lamp is white.\r\rit is sold in pairs by the importer."
    sections = split_ruling(letter(sep="\r\r", description=description))
    assert sections.description == ("The lamp is white.", "it is sold in pairs by the importer.")


SECOND_HOLDING = (
    "The applicable subheading for the gear will be 8483.40.5010, HTSUS, which provides for "
    "gearing."
)


def test_holding_glued_after_a_closing_quote_is_kept() -> None:
    reasoning = (
        "The applicable subheading for the shaft will be 8483.10.5000, HTSUS, which provides "
        "for \u201ctransmission shafts.\u201d The general rate of duty will be Free.\u201d"
        + SECOND_HOLDING
    )
    sections = split_ruling(letter(sep="\r\r", analysis=None).replace(DEFAULT_REASONING, reasoning))
    assert SECOND_HOLDING in sections.holding[-1]
    assert not any("rate of duty" in h for h in sections.holding)


def test_holding_glued_without_a_period_is_kept() -> None:
    reasoning = "The general rate of duty will be 2.7 percent ad valorem " + SECOND_HOLDING
    sections = split_ruling(letter(sep="\r\r").replace(DEFAULT_REASONING, reasoning))
    assert sections.recognized
    assert sections.holding == (SECOND_HOLDING,)
