from tariff_classifier.domain.models import HTSCode
from tariff_classifier.sources.ruling_ids import (
    extract_cited_ids,
    extract_seed_ids,
    ids_in_relation,
    parse_tariffs,
)


def test_seed_ids_from_csv_like_cbp_export() -> None:
    text = (
        "Date Modified, Ruling Number, Collection, Url\r\n"
        "12/3/2026,H349848,HQ,https://rulings.cbp.gov/ruling/H349848\r\n"
        "1/2/2024,882645,NY,https://rulings.cbp.gov/ruling/882645\r\n"
    )
    assert extract_seed_ids(text, csv=True) == {"H349848", "882645"}


def test_seed_ids_ignore_bare_six_digits_outside_links() -> None:
    text = "zip 100071 phone 810570 <a href='/ruling/123456'>"
    assert extract_seed_ids(text) == {"123456"}


def test_seed_ids_lowercase_normalized() -> None:
    assert extract_seed_ids("n123456") == {"N123456"}


def test_cited_ids_real_formats() -> None:
    text = (
        "See New York Ruling Letter N294311. Also NY N312345, HQ H123456, "
        "Headquarters Ruling Letter 951234 and NY 882645. New York, NY 10007."
    )
    assert extract_cited_ids(text, self_id="N366719") == {
        "N294311",
        "N312345",
        "H123456",
        "951234",
        "882645",
    }


def test_cited_ids_excludes_self() -> None:
    text = "N366719 ... In NY N294311 we ruled. N366719"
    assert extract_cited_ids(text, self_id="N366719") == {"N294311"}


def test_ids_in_relation_shapes() -> None:
    assert ids_in_relation(None) == set()
    assert ids_in_relation([]) == set()
    assert ids_in_relation(["N123456"]) == {"N123456"}
    assert ids_in_relation([{"rulingNumber": "H654321"}]) == {"H654321"}


def _digits(codes: tuple[HTSCode, ...]) -> tuple[str, ...]:
    return tuple(code.digits for code in codes)


def test_tariffs_from_field() -> None:
    parsed = parse_tariffs("8507.60.0020", "")
    assert _digits(parsed.codes) == ("8507600020",)
    assert parsed.source == "field"
    assert parsed.n_invalid == 0


def test_tariffs_from_text_when_field_empty() -> None:
    text = "N1 \r\rTARIFF NO.: 8504.40.9580; 8544.42.9090 Example Importer LLC\r"
    parsed = parse_tariffs("", text)
    assert _digits(parsed.codes) == ("8504409580", "8544429090")
    assert parsed.source == "text"


def test_tariffs_union_field_and_text() -> None:
    parsed = parse_tariffs("8504.40.9580", "TARIFF NO.: 8544.42.9090\rDear Sir:")
    assert _digits(parsed.codes) == ("8504409580", "8544429090")
    assert parsed.source == "field+text"


def test_tariffs_from_applicable_subheading_phrase() -> None:
    # Combined classification and origin rulings may have no "TARIFF NO.:" line, and real
    # texts sometimes arrive with line breaks flattened to spaces.
    text = (
        "N366384 CATEGORY: Classification; Origin Example Importer LLC RE: The tariff "
        "classification of spark plugs. The applicable subheading for the automotive "
        "spark plugs will be 8511.10.0000, Harmonized Tariff Schedule of the United States."
    )
    parsed = parse_tariffs("", text)
    assert _digits(parsed.codes) == ("8511100000",)
    assert parsed.source == "text"


def test_tariffs_ignore_suggested_code_without_phrase() -> None:
    text = "In your request, you suggest the correct heading should be 8537.10.9170."
    assert parse_tariffs("", text).codes == ()


def test_tariffs_missing() -> None:
    parsed = parse_tariffs(None, "no codes")
    assert parsed.codes == ()
    assert parsed.source == "missing"


def test_tariffs_invalid_counted_not_kept() -> None:
    parsed = parse_tariffs("8507.6, abc", "")
    assert parsed.codes == ()
    assert parsed.n_invalid == 2
    assert parsed.source == "missing"


def test_tariffs_drop_a_code_that_prefixes_another() -> None:
    # The text often names the subheading ("8528.52") while the field has the full code.
    parsed = parse_tariffs("8528.52.0000", "TARIFF NO.: 8528.52\rDear Sir:")
    assert _digits(parsed.codes) == ("8528520000",)
    assert parsed.source == "field+text"
