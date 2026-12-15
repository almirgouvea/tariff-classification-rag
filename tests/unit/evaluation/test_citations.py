from tariff_classifier.domain.models import HTSCode
from tariff_classifier.evaluation.citations import ruling_codes
from tariff_classifier.evaluation.scoring import Prediction, score, score_citations

from .cases import case, pred

CASES = [case("N1", "8504.40.9580"), case("N2", "8518.30.2000"), case("N9", None)]
CODES = {
    "N700001": (HTSCode.parse("8504.40.9580"),),
    "N700002": (HTSCode.parse("8518.30.1000"), HTSCode.parse("8517.62.0090")),
}


def cited(id: str, code: str | None, *rulings: str) -> Prediction:
    return pred(id, code).model_copy(update={"cited_rulings": rulings})


def test_supported_needs_a_correct_code_and_a_supporting_citation() -> None:
    preds = {
        "N1": cited("N1", "8504.40.9580", "N700002", "N700001"),
        "N2": cited("N2", "8518.30.2000", "N700002"),  # supports 8518.30 at 6 digits
        "N9": pred("N9"),
    }
    m = score_citations(CASES, preds, CODES)
    assert (m.supported_6.k, m.supported_6.n) == (2, 2)


def test_correct_code_without_citation_is_not_supported() -> None:
    preds = {"N1": cited("N1", "8504.40.9580"), "N2": cited("N2", "8504.40.9580", "N700001")}
    m = score_citations(CASES, preds, CODES)
    assert m.supported_6.k == 0  # N1 cites nothing; N2's code is wrong


def test_precision_counts_citations_against_the_predicted_code() -> None:
    preds = {
        "N1": cited("N1", "8504.40.9580", "N700001", "N700002"),
        "N2": cited("N2", "8504.40.9580", "N700001"),  # wrong code, but the citation backs it
    }
    m = score_citations(CASES, preds, CODES)
    assert (m.precision_6.k, m.precision_6.n) == (2, 3)


def test_unknown_ruling_does_not_support() -> None:
    m = score_citations(CASES, {"N1": cited("N1", "8504.40.9580", "N799999")}, CODES)
    assert m.supported_6.k == 0 and (m.precision_6.k, m.precision_6.n) == (0, 1)


def test_runs_without_citations_have_empty_rates() -> None:
    m = score_citations(CASES, {"N1": pred("N1", "8504.40.9580")}, CODES)
    assert m.precision_6.n == 0 and m.precision_6.rate is None
    assert m.supported_6.k == 0


def test_score_adds_citations_only_with_the_ruling_codes() -> None:
    preds = {"N1": cited("N1", "8504.40.9580", "N700001")}
    assert score(CASES, preds).citations is None
    with_codes = score(CASES, preds, ruling_codes=CODES).citations
    assert with_codes is not None and with_codes.supported_6.k == 1


def test_ruling_codes_parses_the_tariffs_column() -> None:
    rows = [
        {"ruling_number": "N700001", "tariffs": "8504.40.9580; 9903.88.15"},
        {"ruling_number": "N700002", "tariffs": ""},
        {"ruling_number": "N700003", "tariffs": "not-a-code;8517.62.0090"},
    ]
    assert ruling_codes(rows) == {
        "N700001": (HTSCode.parse("8504.40.9580"), HTSCode.parse("9903.88.15")),
        "N700002": (),
        "N700003": (HTSCode.parse("8517.62.0090"),),
    }
