import pytest

from tariff_classifier.evalset.redact import (
    REDACTION,
    common_words,
    leftover_terms,
    redact,
    requester_groups,
    requester_keys,
    requester_terms,
)

from .texts import ruling_text


def test_terms_from_address_dear_and_behalf() -> None:
    text = ruling_text() + " We write on behalf of Zenith Lamps LLC, who import it."
    terms = requester_terms(text)
    expected = {"Jane Roe", "Jane", "Roe", "Acme Widgets Inc.", "Acme Widgets", "Acme"}
    expected |= {"Widgets", "Zenith Lamps LLC", "Zenith Lamps", "Zenith", "Lamps"}
    assert expected <= terms
    assert not any(any(ch.isdigit() for ch in t) for t in terms)
    assert {"Ms", "Inc", "LLC", "Main", "Street", "Springfield"}.isdisjoint(terms)


def test_generic_company_words_are_not_single_terms() -> None:
    terms = requester_terms(ruling_text(company="Acme Electronics International Ltd."))
    assert "Acme" in terms
    assert "Electronics" not in terms and "International" not in terms


def test_your_client_takes_the_named_client() -> None:
    terms = requester_terms(ruling_text() + " on behalf of your client, Orion Gadgets Corp., you")
    assert "Orion" in terms and "Gadgets" in terms
    assert "your" not in terms and "client" not in terms


def test_unnamed_client_adds_no_terms() -> None:
    assert requester_terms(ruling_text() + " on behalf of your client.") == requester_terms(
        ruling_text()
    )


def test_dear_line_without_honorific_and_sir_or_madam() -> None:
    assert {"Kim", "Lee"} <= requester_terms(ruling_text(dear="Kim Min Lee"))
    terms = requester_terms(ruling_text(dear="Sir or Madam"))
    assert "Sir" not in terms and "Madam" not in terms


def test_country_line_is_not_a_term() -> None:
    text = ruling_text(street="100 Main Street", city="South Korea", company="Seoul 12 Bldg")
    terms = requester_terms(text)
    assert "Korea" not in terms and "South Korea" not in terms


def test_company_line_with_no_person_line() -> None:
    terms = requester_terms(ruling_text(addressee="Acme Widgets Inc.", company="Attn: Jane Roe"))
    assert {"Acme", "Jane", "Roe"} <= terms


def test_redact_case_insensitive_whole_word_and_possessive() -> None:  # Review Focus 2
    out = redact("ACME makes the lamp; Acme's logo and Acmeville are printed.", frozenset({"Acme"}))
    assert out == f"{REDACTION} makes the lamp; {REDACTION}'s logo and Acmeville are printed."


def test_redact_longest_term_first() -> None:
    out = redact("Sold by Acme Widgets Inc. today.", frozenset({"Acme", "Acme Widgets Inc."}))
    assert out == f"Sold by {REDACTION} today."


def test_brand_equal_to_requester_is_redacted() -> None:
    terms = frozenset({"Acme Widgets", "Acme"})
    out = redact("The Acme Widgets Lumo lamp is sold under the Acme brand.", terms)
    assert "Acme" not in out and "Lumo" in out


@pytest.mark.parametrize("sep", ["  ", "\r", "\r\n", "\r\r"])
def test_terms_with_line_break_styles(sep: str) -> None:  # Review Focus 1
    terms = requester_terms(ruling_text(sep=sep))
    assert {"Roe", "Acme"} <= terms and "Springfield" not in terms


def test_leftover_terms_is_the_gate() -> None:
    assert leftover_terms("A lamp by roe.", frozenset({"Roe"})) == ["Roe"]
    assert leftover_terms(f"A lamp by {REDACTION}.", frozenset({"Roe"})) == []


def test_common_words_are_not_single_terms() -> None:
    text = ruling_text(company="Bright Audio Inc.")
    terms = requester_terms(text, common=frozenset({"audio"}))
    assert {"Bright", "Bright Audio", "Bright Audio Inc."} <= terms
    assert "Audio" not in terms


def test_dear_surname_survives_the_common_word_filter() -> None:
    terms = requester_terms(ruling_text(dear="Mr. Light"), common=frozenset({"light"}))
    assert "Light" in terms


def test_common_words_count_only_other_requesters() -> None:
    pairs = [
        ("An audio amplifier.", frozenset({"Zeta"})),
        ("An audio cable.", frozenset()),
        ("An audio speaker by Samsung.", frozenset({"Samsung"})),
        ("A Samsung phone.", frozenset({"Samsung"})),
    ]
    common = common_words(pairs, min_rulings=3)
    assert "audio" in common and "samsung" not in common and "cable" not in common


def test_compound_name_matches_its_spaced_and_hyphenated_forms() -> None:
    apostrophe = chr(0x2019)  # CBP letters use the typographic apostrophe
    text = f"Made by Light Speed{apostrophe}s team, or Light-Speed, or LIGHTSPEED."
    out = redact(text, frozenset({"Lightspeed"}))
    assert out == f"Made by {REDACTION}{apostrophe}s team, or {REDACTION}, or {REDACTION}."
    assert leftover_terms("A Light Speed headset.", frozenset({"Lightspeed"})) == ["Lightspeed"]


def test_requester_groups_link_rulings_sharing_a_name_word() -> None:
    groups = requester_groups(
        {
            "N1": frozenset({"Zorbo Widgets", "Zorbo", "Widgets"}),
            "N2": frozenset({"ZORBO"}),
            "N3": frozenset({"Zenith"}),
            "N4": frozenset({"Roe"}),
            "N5": frozenset({"Roe"}),
        }
    )
    assert groups["N1"] == groups["N2"] == frozenset({"N1", "N2"})
    assert groups["N3"] == frozenset({"N3"})
    assert groups["N4"] == frozenset({"N4"}) and groups["N5"] == frozenset({"N5"})


@pytest.mark.parametrize("sep", [" ", ""])
def test_terms_from_one_line_and_glued_letters(sep: str) -> None:  # Review Focus 1
    terms = requester_terms(ruling_text(sep=sep))
    assert {"Roe", "Acme", "Widgets"} <= terms
    assert {"Main", "Street", "Springfield"}.isdisjoint(terms)


def test_glued_letter_brand_is_caught_by_the_gate() -> None:
    terms = requester_terms(ruling_text(sep=""))
    assert leftover_terms("The Acme lamp is white.", terms) == ["Acme"]


def test_letter_without_any_name_has_no_terms() -> None:
    text = ruling_text(addressee="", company="", street="", city="", dear="Sir or Madam")
    assert requester_terms(text) == frozenset()


@pytest.mark.parametrize("sep", ["  ", "\r\n", " ", ""])
def test_requester_keys_are_company_words_not_person_names(sep: str) -> None:
    text = ruling_text(addressee="Thomas Roe", dear="Mr. Roe", sep=sep)
    keys = requester_keys(text, requester_terms(text))
    assert {"Acme", "Widgets"} <= keys
    assert {"Thomas", "Roe"}.isdisjoint(keys)


def test_shared_first_name_does_not_link_requesters() -> None:
    a = ruling_text(addressee="Thomas Roe", dear="Mr. Roe")
    b = ruling_text(addressee="Thomas Lee", company="Zorbo Lamps LLC", dear="Mr. Lee")
    keys = {n: requester_keys(t, requester_terms(t)) for n, t in (("N1", a), ("N2", b))}
    assert requester_groups(keys)["N1"] == frozenset({"N1"})


def test_associates_is_a_generic_company_word() -> None:
    terms = requester_terms(ruling_text(company="Zorbo & Associates"))
    assert "Zorbo" in terms and "Associates" not in terms
